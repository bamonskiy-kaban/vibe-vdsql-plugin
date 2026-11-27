"""Extend VisiData's bundled vdsql for DuckDB databases. Import in .visidatarc."""

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from functools import reduce
from operator import and_, or_

import ibis
import sqlglot
from visidata import Path, UNLOADED, vd
from visidata.apps.vdsql import IbisColumn, IbisTableIndexSheet, IbisTableSheet, dtype_to_vdtype
from visidata.sort import edit_ordering

vd.option("db_page_size", 0, "DuckDB rows per page (0 uses ibis_limit or 500)")
vd.option("db_order_keys", "", "Comma-separated unique DuckDB column names for breaking sort ties")

_HIT_CACHE_SIZE = 128


@dataclass(frozen=True)
class Page:
    rows: list
    size: int
    offset: int
    has_next: bool


@dataclass(frozen=True)
class Search:
    columns: tuple[str, ...]
    pattern: str
    backward: bool


def _internal_name(columns, name):
    used = {column.casefold() for column in columns}
    while name.casefold() in used:
        name += "_"
    return name


def _quote(name):
    return '"' + name.replace('"', '""') + '"'


def _order_query(relation, order, keys, columns=None):
    if not order and not keys:
        return relation
    terms = [
        relation[name].desc(nulls_first=False) if descending
        else relation[name].asc(nulls_first=False)
        for name, descending in order
    ]
    ordered_names = {name for name, _ in order}
    terms.extend(relation[name].asc(nulls_first=False) for name in keys if name not in ordered_names)
    if not keys:
        # Rows that differ get a consistent tie-breaker even on views without a
        # primary key. User-supplied unique keys also avoid hashing wide rows.
        fields = {name: relation[name] for name in (columns or relation.columns)}
        terms.append(ibis.struct(fields).hash().asc())
    return relation.order_by(terms)


def _regex_predicate(relation, names, pattern):
    return reduce(or_, [
        relation[name].try_cast("string").re_search(pattern).fill_null(False)
        for name in names
    ])


def _read_page(con, relation, order, keys, selection, size, offset):
    query = relation
    if selection is not None:
        name = _internal_name(relation.columns, "__vd_selected")
        query = relation.mutate(**{name: selection})
    query = _order_query(query, order, keys, relation.columns)
    sql = con.compile(query.limit(size + 1, offset=offset), limit=None)
    rows = con.raw_sql(sql).fetchall()
    return Page(rows[:size], size, offset, len(rows) > size)


def _count(con, relation):
    sql = con.compile(relation.count(), limit=None)
    return con.raw_sql(sql).fetchone()[0]


def _matching_positions(con, ordered, search, origin, backward):
    # Rank the entire ordered relation BEFORE filtering. The positions point
    # into the original sheet and are also valid offsets for the page query.
    sql = con.compile(ordered, limit=None)
    rank = _quote(_internal_name(ordered.columns, "__vd_pos"))
    columns = ", ".join(_quote(name) for name in search.columns)
    tests = " ".join(
        f"WHEN regexp_matches(try_cast({_quote(name)} AS VARCHAR), ?) THEN {index}"
        for index, name in enumerate(search.columns)
    )
    wrap = ">=" if backward else "<="
    direction = "DESC" if backward else "ASC"
    statement = f"""
        WITH ranked AS (
            SELECT row_number() OVER () - 1 AS {rank}, {columns}
            FROM ({sql}) AS source_rows
        ), matches AS (
            SELECT {rank}, CASE {tests} END AS hit
            FROM ranked
        )
        SELECT {rank}, hit
        FROM matches
        WHERE hit IS NOT NULL
        ORDER BY ({rank} {wrap} ?) ASC, {rank} {direction}
        LIMIT {_HIT_CACHE_SIZE}
    """
    parameters = [search.pattern] * len(search.columns) + [origin]
    return con.raw_sql(statement, parameters=parameters).fetchall()


@contextmanager
def _snapshot(con):
    # Keep a count or a search position and its corresponding page on the
    # same read snapshot. vdsql gives each background thread its own connection.
    con.raw_sql("BEGIN TRANSACTION")
    try:
        yield
    finally:
        con.raw_sql("ROLLBACK")


class DuckDBSheet(IbisTableSheet):
    """A vdsql sheet whose query represents every row of the current result."""

    db_order = None         # None picks the initial order; () uses source order.
    db_keys = None
    db_offset = 0
    db_loaded_size = 0
    db_has_next = False
    db_total = None
    db_history = ()
    _db_selection = None
    _db_selected_count = 0
    _db_search = None
    _db_hits = None         # (last visited position, backward, remaining hits)
    _db_busy = False

    def __copy__(self):
        result = super().__copy__()
        result._selectedRows = {}
        result.db_offset = 0
        result.db_loaded_size = 0
        result.db_has_next = False
        result.db_total = None
        result.db_history = ()
        result._db_selection = None
        result._db_selected_count = 0
        result._db_search = None
        result._db_hits = None
        result._db_busy = False
        return result

    @property
    def db_size(self):
        size = min(int(self.options.db_page_size or self.options.ibis_limit or 500), self.options.max_rows)
        if size < 1:
            vd.fail("DuckDB page size must be positive")
        return size

    @property
    def db_page_status(self):
        interval = f"{self.db_offset + 1:,}–{self.db_offset + self.nRows:,}" if self.nRows else "0"
        total = f"/{self.db_total:,}" if self.db_total is not None else ("+" if self.db_has_next else "")
        return f"DB {interval}{total}"

    @property
    def countRows(self):
        return self.nRows if self.db_total is None else self.db_total

    @property
    def countSelectedRows(self):
        return self._db_selected_count

    @property
    def selectedStatus(self):
        if self._db_selection is None:
            return ""
        return f" [:selected_row][:onclick dup-selected]{self._db_selected_count:,} selected[/][/] "

    @property
    def pending_expr(self):
        relation = self._filtered_query()
        return _order_query(relation, self.db_order or (), self.db_keys or ())

    @property
    def base_sql(self):
        return self.ibis_expr_to_sql(_order_query(self.query, self.db_order or (), self.db_keys or ()))

    def _filtered_query(self):
        if self._db_selection is None:
            return self.query
        return self.query.filter(self._db_selection)

    def beforeLoad(self):
        fmt = self.options.disp_rstatus_fmt
        self.options.disp_rstatus_fmt = fmt.replace("{sheet.nRows:9d} {sheet.rowtype}", "{sheet.db_page_status}")

    def reloadColumns(self, expr, start=0):
        # The SQL page uses ordinary DuckDB tuples. In particular, a real
        # database column named __n__ is data here, not vdsql count metadata.
        for index, (name, dtype) in enumerate(expr.schema().items(), start=start):
            key = index - start + 1 if index - start < self.nKeys else 0
            self.addColumn(IbisColumn(name, index, type=dtype_to_vdtype(dtype), keycol=key, ibis_name=name))

    def iterload(self):
        with self.con as con:
            relation = self.query if self.query is not None else self.baseQuery(con)
            keys = self.db_keys
            if keys is None:
                keys = self._parse_keys(self.options.db_order_keys, relation, strict=False)
            keys = tuple(name for name in keys if name in relation.columns)
            order = self.db_order
            if order is None:
                order = self._initial_order(relation, keys)
            order = tuple((name, desc) for name, desc in order if name in relation.columns)
            with _snapshot(con):
                page = _read_page(con, relation, order, keys, None, self.db_size, 0)
                total = self.db_total
                if self.options.sql_always_count:
                    total = _count(con, relation)
        self.query, self.db_order, self.db_keys = relation, order, keys
        self.db_total = total
        self._db_selection, self._db_selected_count = None, 0
        self._db_hits = None
        self.reloadColumns(relation)
        self._set_page_info(page)
        yield from page.rows

    def _initial_order(self, relation, keys):
        names = relation.columns
        timestamp = next((name for name in names if name.casefold() == "ts"), None)
        preferred = timestamp or (names[0] if names and not keys else None)
        return ((preferred, False),) if preferred else ()

    def _ready(self):
        if self.loading or self.rows is UNLOADED or self._db_busy:
            vd.fail("DuckDB query already running on this sheet")

    def _run(self, action, *args):
        self._ready()
        self._db_busy = True

        def run_query():
            try:
                with self.con as con:
                    return action(con, *args)
            finally:
                self._db_busy = False

        try:
            return vd.execAsync(run_query, sheet=self)
        except BaseException:
            self._db_busy = False
            raise

    def _set_page_info(self, page):
        self.db_offset = page.offset
        self.db_loaded_size = page.size
        self.db_has_next = page.has_next
        if not page.has_next and (page.rows or not page.offset):
            self.db_total = page.offset + len(page.rows)

    def _publish_page(self, page, cursor=0):
        self._set_page_info(page)
        self.rows = page.rows
        self._selectedRows = {
            self.rowid(row): row for row in self.rows if self._db_selection is not None and row[-1]
        }
        self.cursorRowIndex = min(max(cursor, 0), max(0, self.nRows - 1))
        self.topRowIndex = 0
        self.recalc()

    def db_status(self):
        suffix = f" | {self._db_selected_count:,} selected" if self._db_selection is not None else ""
        vd.status(self.db_page_status + suffix)

    def _parse_keys(self, text, relation, strict=True):
        names = tuple(dict.fromkeys(name.strip() for name in text.split(",") if name.strip()))
        invalid = [name for name in names if name not in relation.columns]
        if invalid:
            message = "Invalid DuckDB tie-break columns: " + ", ".join(invalid)
            if strict:
                vd.fail(message)
            vd.warning(message)
            return ()
        return names

    def _physical_name(self, column):
        name = getattr(column, "ibis_name", None)
        if name not in self.query.columns:
            vd.fail("Choose a database column")
        return name

    def _search_names(self, allcols):
        columns = self.visibleCols if allcols else (self.cursorCol,)
        names = tuple(dict.fromkeys(getattr(column, "ibis_name", None) for column in columns))
        names = tuple(name for name in names if name in self.query.columns)
        if not names:
            vd.fail("No visible database columns to search")
        return names

    def _pattern(self, pattern):
        if not pattern:
            vd.fail("Empty DuckDB regex")
        flags = self.options.regex_flags.lower()
        if any(flag not in "ims" for flag in flags):
            vd.fail("DuckDB regex_flags supports I, M and S")
        return f"(?{flags}){pattern}" if flags else pattern

    def _change_order(self, con, order, keys):
        page = _read_page(con, self.query, order, keys, self._db_selection, self.db_size, 0)
        self.db_order, self.db_keys = order, keys
        self._db_hits = None
        self._publish_page(page)

    def db_sort(self, desc=False, mode="replace", use_keys=False):
        self._ready()
        columns = self.keyCols if use_keys else [self.cursorCol]
        if not columns:
            vd.fail("Set key columns with ! first")
        names = [self._physical_name(column) for column in columns]
        if mode == "edit":
            # VisiData's edit_ordering uses object identity for its column
            # arguments, so translate to this sheet's columns and back.
            cols = {col.ibis_name: col for col in self.columns if hasattr(col, "ibis_name")}
            existing = [(cols[name], rev) for name, rev in self.db_order if name in cols]
            edited = edit_ordering(existing, columns[0], desc)
            order = tuple((col.ibis_name, rev) for col, rev in edited)
        else:
            order = tuple((name, rev) for name, rev in self.db_order if name not in names) if mode == "add" else ()
            order += tuple((name, desc) for name in names)
        return self._run(self._change_order, order, self.db_keys)

    def db_set_keys(self, text):
        self._ready()
        keys = self._parse_keys(text, self.query)
        return self._run(self._change_order, self.db_order, keys)

    def _page(self, con, offset, size, bottom=False, last=False):
        with _snapshot(con):
            total = None
            if last:
                total = _count(con, self.query)
                offset = (max(total - 1, 0) // size) * size
            page = _read_page(con, self.query, self.db_order, self.db_keys, self._db_selection, size, offset)
        if offset and not page.rows:
            vd.status("No rows on that page. Use gg to return to the beginning.")
            return
        if total is not None:
            self.db_total = total
        self._publish_page(page, len(page.rows) - 1 if bottom else 0)

    def db_page(self, step):
        self._ready()
        if step > 0 and not self.db_has_next:
            vd.status("Last DuckDB page")
            return
        size = self.db_loaded_size
        offset = max(0, self.db_offset + step * size)
        if offset == self.db_offset:
            vd.status("First DuckDB page")
            return
        return self._run(self._page, offset, size, step < 0)

    def db_edge(self, last=False):
        return self._run(self._page, 0, self.db_size, last, last)

    def db_move(self, step):
        if 0 <= self.cursorRowIndex + step < self.nRows:
            self.cursorDown(step)
        elif not self.loading and not self._db_busy and self.rows is not UNLOADED:
            return self.db_page(step)

    def _search(self, con, search, origin, backward):
        cached = self._db_hits if search == self._db_search else None
        with _snapshot(con):
            if cached is not None and cached[:2] == (origin, backward) and cached[2]:
                hits = cached[2]
            else:
                ordered = _order_query(self.query, self.db_order, self.db_keys)
                hits = _matching_positions(con, ordered, search, origin, backward)
            if not hits:
                self._db_search, self._db_hits = search, None
                vd.status("No DuckDB rows match")
                return
            position, index = hits[0]
            size = self.db_loaded_size
            offset = (position // size) * size
            if self.db_offset != offset:
                page = _read_page(con, self.query, self.db_order, self.db_keys, self._db_selection, size, offset)
            else:
                page = None

        cursor = position - offset
        if cursor >= (len(page.rows) if page is not None else self.nRows):
            self._db_hits = None
            vd.fail("DuckDB rows changed during browsing. Refresh with Ctrl+R and search again.")
        if page is not None:
            self._publish_page(page, cursor)
        else:
            self.cursorRowIndex = cursor
        name = search.columns[index]
        for col_index, column in enumerate(self.availCols):
            if getattr(column, "ibis_name", None) == name:
                self.cursorVisibleColIndex = col_index
                break
        self._db_search, self._db_hits = search, (position, backward, hits[1:])
        if (position >= origin if backward else position <= origin):
            vd.status("DuckDB search wrapped")

    def db_search(self, pattern, allcols=False, backward=False):
        self._ready()
        search = Search(self._search_names(allcols), self._pattern(pattern), backward)
        return self._run(self._search, search, self.db_offset + self.cursorRowIndex, backward)

    def db_search_next(self, reverse=False):
        self._ready()
        search = self._db_search
        if search is None:
            vd.fail("Start a DuckDB search with / or g/ first")
        return self._run(self._search, search, self.db_offset + self.cursorRowIndex, search.backward != reverse)

    def db_clear_search(self):
        self._ready()
        self._db_search, self._db_hits = None, None

    def _set_selection(self, con, selection, predicate=None):
        position = self.cursorRowIndex
        relation = self.query
        with _snapshot(con):
            count = 0
            matches = None
            if selection is not None:
                if predicate is None:
                    count = _count(con, relation.filter(selection))
                else:
                    counts = relation.aggregate(
                        selected=selection.cast("int64").sum().fill_null(0),
                        matching=predicate.cast("int64").sum().fill_null(0),
                    )
                    count, matches = con.raw_sql(con.compile(counts, limit=None)).fetchone()
            page = _read_page(
                con, relation, self.db_order, self.db_keys, selection, self.db_loaded_size, self.db_offset
            )
        self._db_selection, self._db_selected_count = selection, count
        self._publish_page(page, position)
        suffix = f" | {matches:,} match this filter" if matches is not None and matches != count else ""
        vd.status(f"{count:,} DuckDB rows selected{suffix}")

    def _select(self, predicate, remove=False):
        self._ready()
        predicate = predicate.fill_null(False)
        previous = self._db_selection
        if remove:
            if previous is None:
                vd.status("0 DuckDB rows selected")
                return
            selection = previous & ~predicate
        elif previous is None or self.options.bulk_select_clear:
            selection = predicate
        else:
            selection = previous | predicate
        return self._run(self._set_selection, selection, predicate)

    def db_regex_select(self, pattern, allcols=False, remove=False):
        self._ready()
        names = self._search_names(allcols)
        return self._select(_regex_predicate(self.query, names, self._pattern(pattern)), remove)

    def _cell_equals(self, name, value):
        column = self.query[name]
        return column.identical_to(ibis.literal(value, type=column.type()))

    def db_select_cell(self):
        self._ready()
        if self.cursorRow is None:
            vd.fail("No DuckDB row at cursor")
        name = self._physical_name(self.cursorCol)
        value = self.cursorRow[self.query.columns.index(name)]
        return self._select(self._cell_equals(name, value))

    def db_select_row(self, remove=False, toggle=False):
        self._ready()
        row = self.cursorRow
        if row is None:
            vd.fail("No DuckDB row at cursor")
        keys = self.db_keys or tuple(self._physical_name(col) for col in self.keyCols)
        if not keys:
            vd.fail("Set a unique key with ! or db-set-key to select individual rows")
        predicate = reduce(and_, [self._cell_equals(name, row[self.query.columns.index(name)]) for name in keys])
        return self._select(predicate, remove or (toggle and self.isSelected(row)))

    def db_select_all(self, mode):
        self._ready()
        selection = None
        if mode != "clear":
            selection = ibis.literal(True)
            if mode == "toggle" and self._db_selection is not None:
                selection = ~self._db_selection
        return self._run(self._set_selection, selection)

    def db_select_expr(self, expression, remove=False):
        self._ready()
        return self._select(self.evalIbisExpr(expression), remove)

    def dup_selected(self):
        self._ready()
        result = copy(self)
        result.query = self._filtered_query()
        result.source = self
        result.db_total = self._db_selected_count if self._db_selection is not None else self.db_total
        result.incrementName()
        result.options.db_page_size = self.options.db_page_size
        result.options.ibis_limit = self.options.ibis_limit
        return result

    def dup_limit(self, limit):
        limit = int(limit)
        if limit < 0:
            vd.fail("DuckDB page size must be positive")
        result = self.dup_selected()
        if limit:
            result.options.db_page_size = limit
            return result
        # The native explicit "no limit" command remains a separate sheet.
        native = IbisTableSheet(result.name, source=self, query=self.pending_expr,
                                ibis_conpool=self.ibis_conpool, ibis_source=self.ibis_source)
        native.options.ibis_limit = 0
        native.options.sql_always_count = False
        return native

    def _change_filter(self, con, relation, history):
        with _snapshot(con):
            total = _count(con, relation)
            page = _read_page(con, relation, self.db_order, self.db_keys, None, self.db_size, 0)
        self.query, self.db_history, self.db_total = relation, history, total
        self._db_selection, self._db_selected_count = None, 0
        self._db_hits = None
        self._publish_page(page)
        self.db_status()

    def _where(self, con, predicate):
        sql = con.compile(self.query, limit=None)
        filtered = con.sql(f"SELECT * FROM ({sql}) AS source_rows WHERE ({predicate})", schema=self.query.schema())
        self._change_filter(con, filtered, self.db_history + (self.query,))

    def db_where(self, predicate):
        if not predicate.strip():
            vd.fail("Enter a DuckDB WHERE expression")
        return self._run(self._where, predicate)

    def db_undo_filter(self, reset=False):
        self._ready()
        if not self.db_history:
            vd.status("No DuckDB WHERE filters to undo")
            return
        if reset:
            return self._run(self._change_filter, self.db_history[0], ())
        return self._run(self._change_filter, self.db_history[-1], self.db_history[:-1])

    def _refresh(self, con):
        size, offset = self.db_size, self.db_offset
        if size != self.db_loaded_size:
            offset = 0
        with _snapshot(con):
            counted = self.db_total is not None or self.options.sql_always_count
            total = _count(con, self.query) if counted else None
            selected = _count(con, self._filtered_query()) if self._db_selection is not None else 0
            page = _read_page(con, self.query, self.db_order, self.db_keys, self._db_selection, size, offset)
            if offset and not page.rows:
                page = _read_page(con, self.query, self.db_order, self.db_keys, self._db_selection, size, 0)
        self.db_total, self._db_selected_count = total, selected
        self._db_hits = None
        self._publish_page(page)

    def db_reload(self):
        return self._run(self._refresh)

    def _count_rows(self, con):
        self.db_total = _count(con, self.query)
        self.db_status()

    def db_count(self):
        return self._run(self._count_rows)

    def rawSql(self, statement):
        return _raw_sheet(self, statement)


def _raw_sheet(owner, statement):
    parsed = sqlglot.parse_one(statement, dialect="duckdb")
    order = () if parsed.args.get("order") else None
    with owner.con as con:
        query = con.sql(statement)
    return DuckDBSheet("rawsql", query=query, source=owner, ibis_source=statement,
                       ibis_conpool=owner.ibis_conpool, db_order=order)


def _is_duckdb_index(sheet):
    source = Path(str(sheet.ibis_conpool.source))
    if source.is_url():
        return str(source).lower().startswith("duckdb://")
    if source.ext.lower() not in {"duckdb", "ddb"}:
        return False
    # VisiData 3.3 leaves local paths unqualified. Qualify them here so
    # both file extensions reach the DuckDB backend.
    sheet.ibis_conpool.source = Path(f"duckdb://{source}")
    return True


_native_iterload = IbisTableIndexSheet.iterload
_native_raw_sql = IbisTableIndexSheet.rawSql


@IbisTableIndexSheet.api
def iterload(sheet):
    if sheet.sheet_type is IbisTableSheet and _is_duckdb_index(sheet):
        sheet.sheet_type = DuckDBSheet
    yield from _native_iterload(sheet)


@IbisTableIndexSheet.api
def rawSql(sheet, statement):
    if _is_duckdb_index(sheet):
        return _raw_sheet(sheet, statement)
    return _native_raw_sql(sheet, statement)


# Match the native longnames so menu actions, replay and existing key bindings
# resolve to these commands only on the DuckDB data sheet.
for binding, name, code, helptext in [
    ("", "sort-asc", "db_sort()", "sort the DuckDB result ascending"),
    ("", "sort-desc", "db_sort(True)", "sort the DuckDB result descending"),
    ("", "sort-asc-add", 'db_sort(mode="add")', "append ascending sort"),
    ("", "sort-desc-add", 'db_sort(True, mode="add")', "append descending sort"),
    ("", "sort-asc-change", 'db_sort(mode="edit")', "change ascending sort"),
    ("", "sort-desc-change", 'db_sort(True, mode="edit")', "change descending sort"),
    ("", "sort-keys-asc", "db_sort(use_keys=True)", "sort by key columns ascending"),
    ("", "sort-keys-desc", "db_sort(True, use_keys=True)", "sort by key columns descending"),
    ("", "sort-keys-asc-add", 'db_sort(mode="add", use_keys=True)', "append ascending key columns"),
    ("", "sort-keys-desc-add", 'db_sort(True, mode="add", use_keys=True)', "append descending key columns"),
    ("", "search-col", 'db_search(input("DuckDB regex: ", type="regex", defaultLast=True))', "find in the current column"),
    ("", "searchr-col", 'db_search(input("DuckDB regex: ", type="regex", defaultLast=True), backward=True)', "find backwards in the current column"),
    ("", "search-cols", 'db_search(input("DuckDB regex: ", type="regex", defaultLast=True), allcols=True)', "find across visible columns"),
    ("", "searchr-cols", 'db_search(input("DuckDB regex: ", type="regex", defaultLast=True), allcols=True, backward=True)', "find backwards across visible columns"),
    ("", "search-next", "db_search_next()", "go to the next DuckDB match"),
    ("", "searchr-next", "db_search_next(reverse=True)", "go to the previous DuckDB match"),
    ("", "select-col-regex", 'db_regex_select(input("DuckDB select regex: ", type="regex", defaultLast=True))', "select matching DuckDB rows"),
    ("", "select-cols-regex", 'db_regex_select(input("DuckDB select regex: ", type="regex", defaultLast=True), allcols=True)', "select across visible columns"),
    ("", "unselect-col-regex", 'db_regex_select(input("DuckDB unselect regex: ", type="regex", defaultLast=True), remove=True)', "deselect matching DuckDB rows"),
    ("", "unselect-cols-regex", 'db_regex_select(input("DuckDB unselect regex: ", type="regex", defaultLast=True), allcols=True, remove=True)', "deselect across visible columns"),
    ("", "select-equal-cell", "db_select_cell()", "select all DuckDB rows equal to the current cell"),
    ("", "select-row", "db_select_row()", "select by the current row key"),
    ("", "unselect-row", "db_select_row(remove=True)", "deselect by the current row key"),
    ("", "stoggle-row", "db_select_row(toggle=True)", "toggle selection by the current row key"),
    ("", "select-rows", 'db_select_all("all")', "select all DuckDB rows"),
    ("", "unselect-rows", 'db_select_all("clear")', "clear DuckDB selection"),
    ("", "stoggle-rows", 'db_select_all("toggle")', "invert DuckDB selection"),
    ("", "select-expr", 'db_select_expr(inputExpr("Select by Ibis expression: "))', "select by Ibis expression"),
    ("", "unselect-expr", 'db_select_expr(inputExpr("Unselect by Ibis expression: "), remove=True)', "deselect by Ibis expression"),
    ("", "go-up", "db_move(-1)", "go up across page boundaries"),
    ("", "go-down", "db_move(1)", "go down across page boundaries"),
    ("", "go-top", "db_edge()", "go to the first DuckDB row"),
    ("", "go-bottom", "db_edge(True)", "go to the last DuckDB row"),
    ("zCtrl+N", "db-next-page", "db_page(1)", "load the next DuckDB page"),
    ("zCtrl+P", "db-prev-page", "db_page(-1)", "load the previous DuckDB page"),
    ("", "reload-sheet", "db_reload()", "refresh the current DuckDB page"),
    ("", "db-browse", "db_status()", "show DuckDB browser status"),
    ("", "db-status", "db_status()", "show loaded interval and known counts"),
    ("", "db-count", "db_count()", "count all rows in the current DuckDB result"),
    ("", "db-set-key", 'db_set_keys(input("Unique columns, comma-separated: "))', "set sort tie-break columns"),
    ("", "db-where", 'db_where(input("DuckDB WHERE expression: "))', "apply and count a SQL filter"),
    ("", "db-undo-filter", "db_undo_filter()", "undo the last DuckDB WHERE filter"),
    ("", "db-reset", "db_undo_filter(reset=True)", "remove this sheet's DuckDB WHERE filters"),
    ("", "db-clear-search", "db_clear_search()", "clear the last search"),
]:
    DuckDBSheet.addCommand(binding, name, code, helptext)
