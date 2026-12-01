"""Extend VisiData's bundled vdsql for DuckDB databases. Import in .visidatarc."""

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field
from functools import cached_property, reduce
import json
from operator import and_, or_

import ibis
import sqlglot
from ibis.backends.sql.compilers.duckdb import DuckDBCompiler
from ibis.expr import datashape as ds
from ibis.expr import datatypes as dt
from ibis.expr import operations as ops
from visidata import Path, UNLOADED, getitemdef, vd
from visidata.apps.vdsql import IbisColumn, IbisTableIndexSheet, IbisTableSheet, dtype_to_vdtype
from visidata.features.expand_cols import ExpandedColumn, _createExpandedColumns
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
class NestedField:
    root: str
    path: tuple
    sort_cast: str = field(compare=False)

    def extract(self, relation):
        value = relation[self.root]
        for key in self.path:
            dtype = value.type()
            if dtype.is_json() and isinstance(key, str):
                value = value["$." + json.dumps(key, ensure_ascii=False)]
            elif dtype.is_map():
                value = value.get(key)
            else:
                value = value[key]
        return value


@dataclass(frozen=True)
class Search:
    columns: tuple[str | NestedField, ...]
    pattern: str
    backward: bool


@dataclass(frozen=True)
class SQLSearch:
    condition: str
    backward: bool


def _sql_condition(text):
    if not text.strip():
        vd.fail("Enter a DuckDB WHERE expression")
    # Parse as a value so the input can be a condition, but not a statement
    # or a sequence of statements.
    condition = sqlglot.parse_one(text, read="duckdb", into=sqlglot.exp.Condition)
    if isinstance(condition, sqlglot.exp.Block):
        vd.fail("Enter exactly one DuckDB WHERE expression")
    if condition.find(sqlglot.exp.Columns):
        vd.fail("DuckDB WHERE expression must produce one boolean value per row")
    return condition.sql(dialect="duckdb")


class DuckDBCondition(ops.Value):
    fields: ops.Value[dt.Struct]
    sql: str
    shape = ds.columnar
    dtype = dt.boolean


class _ConditionCompiler(DuckDBCompiler):
    def visit_DuckDBCondition(self, op, *, fields, sql):
        exp = sqlglot.exp
        expression = sqlglot.parse_one(sql, read="duckdb", into=exp.Condition)
        columns = {item.name.casefold(): item.expression for item in fields.expressions}

        def qualify(node):
            if not isinstance(node, exp.Column):
                return node
            parts = node.parts
            source_qualified = len(parts) > 1 and parts[0].name.casefold() == "source_rows"
            if node.find_ancestor(exp.Query) and not source_qualified:
                return node
            if source_qualified:
                parts = parts[1:]
            value = columns.get(parts[0].name.casefold())
            if value is None:
                return node
            value = value.copy()
            for part in parts[1:]:
                value = exp.Dot(this=value, expression=part.copy())
            return value

        return exp.Paren(this=expression.transform(qualify))


def _where_expression(relation, condition):
    fields = ibis.struct({name: relation[name] for name in relation.columns})
    return DuckDBCondition(fields.op(), condition).to_expr()


def _compile_sql(con, expression, *, pretty=False):
    compiler = con.compiler
    con.compiler = _ConditionCompiler()
    try:
        return con.compile(expression, limit=None, pretty=pretty)
    finally:
        con.compiler = compiler


def _internal_name(columns, name):
    used = {column.casefold() for column in columns}
    while name.casefold() in used:
        name += "_"
    return name


def _quote(name):
    return '"' + name.replace('"', '""') + '"'


@ibis.udf.scalar.builtin(name="json_extract_string")
def _json_text(value: dt.JSON, path: str) -> str:
    """Use DuckDB's unquoted text conversion for a JSON value."""


def _field_ref(column):
    if isinstance(column, DuckDBExpandedColumn):
        return column.db_field
    return getattr(column, "ibis_name", None)


def _field_root(ref):
    return ref.root if isinstance(ref, NestedField) else ref


def _search_text(relation, ref):
    if isinstance(ref, NestedField):
        value = ref.extract(relation)
        if value.type().is_json():
            return _json_text(value, "$")
    else:
        value = relation[ref]
    return value.try_cast("string")


def _sort_value(relation, ref):
    if not isinstance(ref, NestedField):
        return relation[ref]
    value = ref.extract(relation)
    if not value.type().is_json():
        return value
    if ref.sort_cast == "string":
        return _json_text(value, "$")
    return value.try_cast(ref.sort_cast)


def _order_query(relation, order, keys):
    if not order and not keys:
        return relation
    position = None
    if not keys:
        # A row's position in a stable input stream keeps tied rows on the
        # same pages without comparing or hashing the rest of their columns.
        position = _internal_name(relation.columns, "__vd_input_pos")
        relation = relation.mutate(**{position: ibis.row_number().over()})
    terms = []
    for ref, descending in order:
        value = _sort_value(relation, ref)
        terms.append(value.desc(nulls_first=False) if descending else value.asc(nulls_first=False))
    ordered_names = {ref for ref, _ in order}
    terms.extend(relation[name].asc(nulls_first=False) for name in keys if name not in ordered_names)
    if position is not None:
        terms.append(relation[position].asc())
    result = relation.order_by(terms)
    return result if position is None else result.drop(position)


def _regex_predicate(relation, names, pattern):
    return reduce(or_, [
        _search_text(relation, name).re_search(pattern).fill_null(False)
        for name in names
    ])


def _read_page(con, relation, order, keys, selection, size, offset):
    query = relation
    if selection is not None:
        name = _internal_name(relation.columns, "__vd_selected")
        query = relation.mutate(**{name: selection})
    query = _order_query(query, order, keys)
    sql = _compile_sql(con, query.limit(size + 1, offset=offset))
    rows = con.raw_sql(sql).fetchall()
    return Page(rows[:size], size, offset, len(rows) > size)


def _count(con, relation):
    sql = _compile_sql(con, relation.count())
    return con.raw_sql(sql).fetchone()[0]


def _matching_positions(con, ordered, pattern, origin, backward):
    # Rank the entire ordered relation BEFORE filtering. The positions point
    # into the original sheet and are also valid offsets for the page query.
    if isinstance(pattern, SQLSearch):
        match = _where_expression(ordered, pattern.condition).name("__vd_search")
        sql = _compile_sql(con, ordered.select(match))
        rank = _quote("__vd_pos")
        tests = 'WHEN "__vd_search" THEN 0'
        parameters = [origin]
    else:
        aliases = tuple(f"__vd_search_{index}" for index in range(len(pattern.columns)))
        projection = ordered.select(
            _search_text(ordered, ref).name(alias) for alias, ref in zip(aliases, pattern.columns)
        )
        sql = _compile_sql(con, projection)
        rank = _quote("__vd_pos")
        tests = " ".join(
            f"WHEN regexp_matches({_quote(alias)}, ?) THEN {index}"
            for index, alias in enumerate(aliases)
        )
        parameters = [pattern.pattern] * len(pattern.columns) + [origin]
    wrap = ">=" if backward else "<="
    direction = "DESC" if backward else "ASC"
    statement = f"""
        WITH ranked AS (
            SELECT row_number() OVER () - 1 AS {rank}, *
            FROM ({sql}) AS source_rows
        ), matches AS (
            SELECT {rank}, CASE {tests} END AS hit
            FROM ranked AS source_rows
        )
        SELECT {rank}, hit
        FROM matches
        WHERE hit IS NOT NULL
        ORDER BY ({rank} {wrap} ?) ASC, {rank} {direction}
        LIMIT {_HIT_CACHE_SIZE}
    """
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


def _compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _apply_converter(converter, value):
    return converter(value) if converter is not None and value is not None else value


def _json_converter(dtype, convert_json):
    """Selectively convert JSON leaves, preserving DuckDB's native containers."""
    if dtype.is_json():
        return convert_json
    if dtype.is_struct():
        converters = {name: _json_converter(item, convert_json) for name, item in dtype.fields.items()}
        if any(converters.values()):
            return lambda value: {name: _apply_converter(converters[name], field) for name, field in value.items()}
    if dtype.is_array():
        convert = _json_converter(dtype.value_type, convert_json)
        if convert is not None:
            return lambda value: [_apply_converter(convert, item) for item in value]
    if dtype.is_map():
        convert = _json_converter(dtype.value_type, convert_json)
        if convert is not None:
            return lambda value: {key: _apply_converter(convert, item) for key, item in value.items()}
    return None


def _expand_nested(column, rows):
    values = [column.getValue(row) for row in rows if row is not None]
    containers = [value for value in values if isinstance(value, (dict, list, tuple))]
    if not containers:
        return []
    first = containers[0]
    same_shape = [value for value in containers if isinstance(value, dict) == isinstance(first, dict)]
    templates = _createExpandedColumns(first, column, same_shape)

    ref = _field_ref(column)
    parent_path = ref.path if isinstance(ref, NestedField) else ()
    index = column.sheet.columns.index(column)
    new_columns = []
    for template in templates:
        sort_cast = {bool: "boolean", int: "int64", float: "float64"}.get(template.type, "string")
        child = DuckDBExpandedColumn(
            template.name, type=template.type, origCol=column, expr=template.expr,
            db_field=NestedField(_field_root(ref), parent_path + (template.expr,), sort_cast),
        )
        new_columns.append(child)
    for offset, child in enumerate(new_columns, start=1):
        column.sheet.addColumn(child, index=index + offset)
    if new_columns:
        column.hide()
    return new_columns


class DuckDBColumn(IbisColumn):
    def calcValue(self, row):
        return _apply_converter(self.decode_json, super().calcValue(row))

    def literal_value(self, row):
        return super().calcValue(row)

    def expand(self, rows):
        return _expand_nested(self, rows)


class DuckDBExpandedColumn(ExpandedColumn):
    def calcValue(self, row):
        value = self.origCol.getValue(row)
        if isinstance(value, (dict, list, tuple)):
            return getitemdef(value, self.expr)

    def literal_value(self, row):
        value = self.getValue(row)
        return _compact_json(value) if self.ibis_type.is_json() and value is not None else value

    @property
    def ibis_type(self):
        return self.db_field.extract(self.sheet.query).type()

    def get_ibis_col(self, query, typed=False):
        value = _sort_value(query, self.db_field) if typed else self.db_field.extract(query)
        return value.name(self.name)

    def expand(self, rows):
        return _expand_nested(self, rows)


def _expanded_parents(column):
    while isinstance(column, DuckDBExpandedColumn):
        column = column.origCol
        yield column


_SQL_SIDEBARS = (
    ("pending_sql", "SQL (pending)"),
    ("base_sql", "SQL (base)"),
    ("str_current_expr", "Ibis expr (current)"),
    ("str_pending_expr", "Ibis expr (pending)"),
    ("_column_sql", "Column SQL"),
)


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
    _db_sql_where = ()       # selection before each successful db-where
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
        result._db_sql_where = ()
        result._db_search = None
        result._db_hits = None
        result._db_busy = False
        result._invalidate_sql_sidebar()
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
        return _order_query(self._filtered_query(), self.db_order or (), self.db_keys or ())

    @cached_property
    def pending_sql(self):
        return self.ibis_expr_to_sql(self.pending_expr)

    @cached_property
    def base_sql(self):
        return self.ibis_expr_to_sql(_order_query(self.query, self.db_order or (), self.db_keys or ()))

    def _invalidate_sql_sidebar(self):
        self.__dict__.pop("pending_sql", None)
        self.__dict__.pop("base_sql", None)
        self.__dict__.pop("_db_column_sql", None)
        self.__dict__.pop("_db_sidebar_panels", None)

    @property
    def help_sidebars(self):
        base = super(IbisTableSheet, self).help_sidebars
        if self.query is None:
            return base
        sidebar = self.options.disp_ibis_sidebar
        if not sidebar:
            return base
        cached = self.__dict__.get("_db_sidebar_panels")
        if cached is not None and cached[0] == sidebar:
            return cached[1] + base
        preferred = {
            "curcol_sql": "_column_sql",
            "ibis_current_expr": "str_current_expr",
            "pending_expr": "str_pending_expr",
        }.get(sidebar, sidebar)
        choices = sorted(_SQL_SIDEBARS, key=lambda panel: panel[0] != preferred)
        sql_panels = [lambda a=attr, t=title: (str(getattr(self, a) or ""), t)
                      for attr, title in choices]
        self._db_sidebar_panels = (sidebar, sql_panels)
        return sql_panels + base

    def ibis_expr_to_sql(self, expr, fragment=False):
        # The native vdsql implementation in 3.3 uses the old Ibis compiler.
        with self.con as con:
            return _compile_sql(con, expr, pretty=True)

    @property
    def _column_sql(self):
        column = self.cursorCol
        cached = self.__dict__.get("_db_column_sql")
        if cached is not None and cached[0] is column:
            return cached[1]
        sql = self.curcol_sql
        self._db_column_sql = (column, sql)
        return sql

    @property
    def curcol_sql(self):
        if self.query is None:
            return None
        ref = _field_ref(self.cursorCol)
        if _field_root(ref) in self.query.columns:
            value = ref.extract(self.query) if isinstance(ref, NestedField) else self.query[ref]
            return self.ibis_expr_to_sql(value, fragment=True)

    def choose_sidebar(self):
        choices = [{"key": attr, "value": title} for attr, title in _SQL_SIDEBARS]
        choice = vd.chooseOne(choices)
        if choice:
            self.options.disp_ibis_sidebar = choice

    def _filtered_query(self):
        if self._db_selection is None:
            return self.query
        return self.query.filter(self._db_selection)

    def beforeLoad(self):
        fmt = self.options.disp_rstatus_fmt
        self.options.disp_rstatus_fmt = fmt.replace("{sheet.nRows:9d} {sheet.rowtype}", "{sheet.db_page_status}")

    def resetCols(self):
        super().resetCols()
        if self.initialCols:
            mapping = dict(zip(self.initialCols, self.columns))
            for original, cloned in mapping.items():
                if isinstance(original, DuckDBExpandedColumn):
                    cloned.origCol = mapping.get(original.origCol, original.origCol)

    def reloadColumns(self, expr, start=0):
        # The SQL page uses ordinary DuckDB tuples. In particular, a real
        # database column named __n__ is data here, not vdsql count metadata.
        if self.initialCols:
            return  # A duplicate of an existing sheet already has its column layout.
        for index, (name, dtype) in enumerate(expr.schema().items(), start=start):
            key = index - start + 1 if index - start < self.nKeys else 0
            decoder = _json_converter(dtype, json.loads)
            self.addColumn(DuckDBColumn(
                name, index, type=dtype_to_vdtype(dtype), keycol=key, ibis_name=name,
                decode_json=decoder, cache=decoder is not None,
            ))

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
            order = tuple((ref, desc) for ref, desc in order if _field_root(ref) in relation.columns)
            with _snapshot(con):
                page = _read_page(con, relation, order, keys, None, self.db_size, 0)
                total = self.db_total
                if self.options.sql_always_count:
                    total = _count(con, relation)
        self.query, self.db_order, self.db_keys = relation, order, keys
        self.db_total = total
        self._db_selection, self._db_selected_count = None, 0
        self._db_sql_where = ()
        self._db_hits = None
        self._invalidate_sql_sidebar()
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

    def _run(self, action, *args, **kwargs):
        self._ready()
        self._db_busy = True

        def run_query():
            try:
                with self.con as con:
                    return action(con, *args, **kwargs)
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

    def _publish_page(self, page, cursor=0, top=0):
        self._set_page_info(page)
        self.rows = page.rows
        self._selectedRows = {
            self.rowid(row): row for row in self.rows if self._db_selection is not None and row[-1]
        }
        self.cursorRowIndex = min(max(cursor, 0), max(0, self.nRows - 1))
        self.topRowIndex = min(top, self.cursorRowIndex)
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

    def _database_field(self, column):
        ref = _field_ref(column)
        if _field_root(ref) not in self.query.columns:
            vd.fail("Choose a database column")
        return ref

    def _search_columns(self, allcols):
        columns = self.visibleCols if allcols else (self.cursorCol,)
        refs = tuple(dict.fromkeys(_field_ref(column) for column in columns))
        refs = tuple(ref for ref in refs if _field_root(ref) in self.query.columns)
        if not refs:
            vd.fail("No visible database columns to search")
        return refs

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
        self._invalidate_sql_sidebar()
        self._publish_page(page)

    def db_sort(self, desc=False, mode="replace", use_keys=False):
        self._ready()
        columns = self.keyCols if use_keys else [self.cursorCol]
        if not columns:
            vd.fail("Set key columns with ! first")
        refs = [self._database_field(column) for column in columns]
        if mode == "edit":
            # VisiData's edit_ordering uses object identity for its column
            # arguments, so translate to this sheet's columns and back.
            cols = {_field_ref(col): col for col in self.columns}
            existing = [(cols[ref], rev) for ref, rev in self.db_order if ref in cols]
            edited = edit_ordering(existing, columns[0], desc)
            order = tuple((_field_ref(col), rev) for col, rev in edited)
        else:
            order = tuple((ref, rev) for ref, rev in self.db_order if ref not in refs) if mode == "add" else ()
            order += tuple((ref, desc) for ref in refs)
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
        if isinstance(search, Search):
            ref = search.columns[index]
            for col_index, column in enumerate(self.availCols):
                if _field_ref(column) == ref:
                    self.cursorVisibleColIndex = col_index
                    break
        self._db_search, self._db_hits = search, (position, backward, hits[1:])
        if (position >= origin if backward else position <= origin):
            vd.status("DuckDB search wrapped")

    def db_search(self, pattern, allcols=False, backward=False):
        self._ready()
        search = Search(self._search_columns(allcols), self._pattern(pattern), backward)
        return self._run(self._search, search, self.db_offset + self.cursorRowIndex, backward)

    def db_sql_search(self, condition, backward=False):
        search = SQLSearch(_sql_condition(condition), backward)
        return self._run(self._search, search, self.db_offset + self.cursorRowIndex, backward)

    def db_search_next(self, reverse=False):
        self._ready()
        search = self._db_search
        if search is None:
            vd.fail("Start a DuckDB search with /, g/ or db-search first")
        return self._run(self._search, search, self.db_offset + self.cursorRowIndex, search.backward != reverse)

    def db_clear_search(self):
        self._ready()
        self._db_search, self._db_hits = None, None

    def db_expand(self, depth, allcols=False):
        self._ready()
        columns = self.visibleCols if allcols else [self.cursorCol]
        return self.expand_cols_deep(columns, depth=depth)

    def db_contract(self, depth, allcols=False):
        self._ready()
        columns = self.visibleCols if allcols else [self.cursorCol]
        parents = set()
        for column in columns:
            ancestors = list(_expanded_parents(column))
            if ancestors:
                level = min(depth, len(ancestors)) if depth > 0 else len(ancestors)
                parents.add(ancestors[level - 1])
        if not parents:
            return
        vd.addUndo(setattr, self, "columns", self.columns)
        self.columns = [column for column in self.columns if parents.isdisjoint(_expanded_parents(column))]
        for column in self.columns:
            if column in parents:
                column.hide(False)

    def _set_selection(self, con, selection, predicate=None, *, sql_history=None):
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
                    count, matches = con.raw_sql(_compile_sql(con, counts)).fetchone()
            page = _read_page(
                con, relation, self.db_order, self.db_keys, selection, self.db_loaded_size, self.db_offset
            )
        if sql_history is not None:
            self._db_sql_where = sql_history
        self._db_selection, self._db_selected_count = selection, count
        self._invalidate_sql_sidebar()
        self._publish_page(page, self.cursorRowIndex, top=self.topRowIndex)
        suffix = f" | {matches:,} match this filter" if matches is not None and matches != count else ""
        vd.status(f"{count:,} DuckDB rows selected{suffix}")

    def _next_selection(self, previous, predicate, remove=False):
        if remove:
            return previous & ~predicate
        if previous is None or self.options.bulk_select_clear:
            return predicate
        return previous | predicate

    def _select(self, predicate, remove=False):
        self._ready()
        predicate = predicate.fill_null(False)
        previous = self._db_selection
        if remove and previous is None:
            vd.status("0 DuckDB rows selected")
            return
        selection = self._next_selection(previous, predicate, remove)
        return self._run(self._set_selection, selection, predicate)

    def db_regex_select(self, pattern, allcols=False, remove=False):
        self._ready()
        refs = self._search_columns(allcols)
        return self._select(_regex_predicate(self.query, refs, self._pattern(pattern)), remove)

    def _cell_equals(self, ref, value):
        column = ref.extract(self.query) if isinstance(ref, NestedField) else self.query[ref]
        if column.type().is_json():
            column = column.cast("string")
            if isinstance(ref, NestedField) and value is None:
                return column.isnull() | (column == "null")
        predicate = column.identical_to(ibis.literal(value, type=column.type()))
        return predicate

    def db_select_cell(self):
        self._ready()
        if self.cursorRow is None:
            vd.fail("No DuckDB row at cursor")
        column = self.cursorCol
        ref = self._database_field(column)
        return self._select(self._cell_equals(ref, column.literal_value(self.cursorRow)))

    def db_select_row(self, remove=False, toggle=False):
        self._ready()
        row = self.cursorRow
        if row is None:
            vd.fail("No DuckDB row at cursor")
        columns = [self._db_root_column(name) for name in self.db_keys] if self.db_keys else self.keyCols
        if not columns:
            vd.fail("Set a unique key with ! or db-set-key to select individual rows")
        predicate = reduce(and_, [
            self._cell_equals(self._database_field(column), column.literal_value(row)) for column in columns
        ])
        return self._select(predicate, remove or (toggle and self.isSelected(row)))

    def _db_root_column(self, name):
        return next(col for col in self.columns if getattr(col, "ibis_name", None) == name)

    def db_select_all(self, mode):
        self._ready()
        selection = None
        if mode != "clear":
            selection = ibis.literal(True)
            if mode == "toggle" and self._db_selection is not None:
                selection = ~self._db_selection
        return self._run(self._set_selection, selection, sql_history=() if mode == "clear" else None)

    def db_select_expr(self, expression, remove=False):
        self._ready()
        return self._select(self.evalIbisExpr(expression), remove)

    def _selected_query(self):
        relation = self._filtered_query()
        if relation is self.query:
            return relation
        # Compile to ordinary SQL for downstream vdsql commands that use the native Ibis
        # compiler when opening another sheet or computing aggregates.
        with self.con as con:
            return con.sql(_compile_sql(con, relation), schema=relation.schema())

    def dup_selected(self):
        self._ready()
        result = copy(self)
        result.query = self._selected_query()
        result.source = self
        result.initialCols = tuple(self.columns)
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
        with self.con as con:
            sql = _compile_sql(con, self.pending_expr)
            query = con.sql(sql, schema=self.query.schema())
        native = IbisTableSheet(result.name, source=self, query=query,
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
        self._db_sql_where = ()
        self._db_hits = None
        self._invalidate_sql_sidebar()
        self._publish_page(page)
        self.db_status()

    def _where(self, con, condition):
        match = _where_expression(self.query, condition).fill_null(False)
        previous = self._db_selection
        if previous is None:
            selection = match
        else:
            selection = previous & match
        history = self._db_sql_where + (previous,)
        self._set_selection(con, selection, sql_history=history)

    def db_where(self, predicate):
        return self._run(self._where, _sql_condition(predicate))

    def _restore_sql_selection(self, con, reset=False):
        selection = self._db_sql_where[0 if reset else -1]
        history = () if reset else self._db_sql_where[:-1]
        self._set_selection(con, selection, sql_history=history)

    def _filter(self, con, condition):
        source = _compile_sql(con, self.query)
        sql = f"SELECT * FROM ({source}) AS source_rows WHERE ({condition})"
        filtered = con.sql(sql, schema=self.query.schema())
        self._change_filter(con, filtered, self.db_history + (self.query,))

    def db_filter(self, predicate):
        return self._run(self._filter, _sql_condition(predicate))

    def db_undo_filter(self, reset=False):
        self._ready()
        if self._db_sql_where:
            if not reset or not self.db_history:
                return self._run(self._restore_sql_selection, reset)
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
        self._invalidate_sql_sidebar()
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
    ("", "expand-col", "db_expand(1)", "expand the current DuckDB column one level"),
    ("", "expand-cols", "db_expand(1, allcols=True)", "expand visible DuckDB columns one level"),
    ("", "expand-col-depth", 'db_expand(int(input("expand depth=", value=0)))', "expand the current DuckDB column"),
    ("", "expand-cols-depth", 'db_expand(int(input("expand depth=", value=0)), allcols=True)', "expand visible DuckDB columns"),
    ("", "contract-col", "db_contract(1)", "collapse the current DuckDB column"),
    ("", "contract-col-depth", 'db_contract(int(input("contract depth=", value=0)))', "collapse the current DuckDB column"),
    ("", "contract-cols", "db_contract(1, allcols=True)", "collapse visible DuckDB columns"),
    ("", "contract-cols-depth", 'db_contract(int(input("contract depth=", value=0)), allcols=True)', "collapse visible DuckDB columns"),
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
    ("", "go-top", "db_edge()", "go to the first DuckDB row"),
    ("", "go-bottom", "db_edge(True)", "go to the last DuckDB row"),
    ("Ctrl+N", "db-next-page", "db_page(1)", "load the next DuckDB page"),
    ("Ctrl+P", "db-prev-page", "db_page(-1)", "load the previous DuckDB page"),
    ("", "reload-sheet", "db_reload()", "refresh the current DuckDB page"),
    ("", "db-browse", "db_status()", "show DuckDB browser status"),
    ("", "db-status", "db_status()", "show loaded interval and known counts"),
    ("", "db-count", "db_count()", "count all rows in the current DuckDB result"),
    ("", "db-set-key", 'db_set_keys(input("Unique columns, comma-separated: "))', "set sort tie-break columns"),
    ("", "db-where", 'db_where(input("DuckDB WHERE selection: "))', "select and count rows matching a SQL condition"),
    ("", "db-search", 'db_sql_search(input("DuckDB WHERE search: "))', "go to the next row matching a SQL condition"),
    ("", "db-filter", 'db_filter(input("DuckDB WHERE expression: "))', "apply and count an in-place SQL filter"),
    ("", "db-undo-filter", "db_undo_filter()", "undo the last DuckDB WHERE filter"),
    ("", "db-reset", "db_undo_filter(reset=True)", "remove this sheet's DuckDB WHERE filters"),
    ("", "db-clear-search", "db_clear_search()", "clear the last search"),
]:
    DuckDBSheet.addCommand(binding, name, code, helptext)

DuckDBSheet.bindkey("zCtrl+N", "db-next-page")
DuckDBSheet.bindkey("zCtrl+P", "db-prev-page")
