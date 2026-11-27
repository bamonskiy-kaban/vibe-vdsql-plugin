"""Integration tests with the actual VisiData loader and DuckDB engine."""

import duckdb
import pytest
from visidata import Path as VdPath, vd

from vdsql_paged import DuckDBSheet


def wait(thread=None):
    if thread is not None:
        vd.sync(thread)
        assert getattr(thread, "exception", None) is None
    else:
        before = len(vd.lastErrors)
        vd.sync()
        assert len(vd.lastErrors) == before, vd.lastErrors[-1:]


def ids(sheet):
    return [row[0] for row in sheet.rows]


def current_id(sheet):
    return sheet.cursorRow[0]


def column(sheet, name):
    sheet.cursorVisibleColIndex = next(
        i for i, col in enumerate(sheet.availCols) if getattr(col, "ibis_name", col.name) == name
    )


def command(sheet, key, argument=None):
    name = sheet.getCommand(vd.prettykeys(key)).longname
    if argument is not None:
        vd.injectInput(argument)
    before = len(vd.lastErrors)
    assert not sheet.execCommand(name)
    vd.sync()
    assert len(vd.lastErrors) == before, vd.lastErrors[-1:]


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "events.duckdb"
    with duckdb.connect(str(path)) as connection:
        connection.execute("""
            CREATE TABLE events AS
            SELECT i AS event_id,
                   TIMESTAMP '2025-01-01' + (i // 3) * INTERVAL '1 day' AS ts,
                   CASE WHEN i IN (3, 32, 42, 60) THEN 'needle'
                        WHEN i % 7 = 0 THEN NULL
                        WHEN i % 4 = 0 THEN 'other'
                        ELSE 'noise' END AS msg,
                   json_object('id', i, 'hint', CASE WHEN i = 48 THEN 'needle' ELSE 'x' END) AS extra,
                   i AS "__vd_pos", i AS "__vd_selected", i AS "__n__",
                   CASE WHEN i = 55 THEN 'O''Reilly' ELSE 'empty' END AS "a""b"
            FROM range(65) data(i)
            ORDER BY (i * 19) % 65
        """)
        connection.execute("CREATE VIEW events_view AS SELECT * FROM events")
    index = vd.openSource(VdPath(str(path)), filetype="vdsql")
    vd.push(index)
    wait()

    def open_sheet(name="events", keys="event_id", always_count=False):
        sheet = next(row for row in index.rows if row.name == name)
        assert isinstance(sheet, DuckDBSheet)
        sheet.options.db_page_size = 5
        sheet.options.db_order_keys = keys
        sheet.options.sql_always_count = always_count
        vd.push(sheet)
        wait()
        assert sheet.db_loaded_size == 5, vd.lastErrors[-1:]
        return sheet

    return path, index, open_sheet


@pytest.mark.parametrize("name", ["events", "events_view"])
def test_sorting_precedes_limit_even_with_native_always_count(database, name):
    path, _, open_sheet = database
    sheet = open_sheet(name, always_count=True)
    assert sheet.db_total == 65
    column(sheet, "ts")
    command(sheet, "]")
    with duckdb.connect(str(path)) as con:
        expected = [row[0] for row in con.execute(
            f"SELECT event_id FROM {name} ORDER BY ts DESC NULLS LAST, event_id"
        ).fetchall()]
    assert ids(sheet) == expected[:5]
    all_rows = ids(sheet)
    while sheet.db_has_next:
        wait(sheet.db_page(1))
        assert len(sheet.rows) <= 5
        all_rows.extend(ids(sheet))
    assert all_rows == expected
    command(sheet, "[")
    assert ids(sheet) == list(range(5))
    command(sheet, "G")
    assert current_id(sheet) == 64
    assert sheet.db_total == 65
    command(sheet, "gg")
    assert current_id(sheet) == 0
    for _ in range(5):
        command(sheet, "j")
    assert current_id(sheet) == 5
    command(sheet, "k")
    assert current_id(sheet) == 4


def test_sort_with_tied_values_without_configured_keys(database):
    _, _, open_sheet = database
    sheet = open_sheet("events_view", keys="")
    column(sheet, "ts")
    wait(sheet.db_sort(True))
    seen = []
    while True:
        seen.extend(ids(sheet))
        if not sheet.db_has_next:
            break
        wait(sheet.db_page(1))
    assert sorted(seen) == list(range(65))
    assert [i // 3 for i in seen] == sorted((i // 3 for i in seen), reverse=True)
    wait(sheet.db_edge())
    assert ids(sheet) == seen[:5]
    column(sheet, "msg")
    command(sheet, "z]")
    assert sheet.db_order == (("ts", True), ("msg", True))


def test_search_moves_within_full_sheet_and_wraps(database):
    _, _, open_sheet = database
    sheet = open_sheet()
    column(sheet, "msg")
    command(sheet, "/", "needle")
    assert current_id(sheet) == 3
    assert ids(sheet) == list(range(5))
    command(sheet, "n")
    assert current_id(sheet) == 32
    assert ids(sheet) == list(range(30, 35))
    assert sheet.db_total is None
    command(sheet, "n")
    assert current_id(sheet) == 42
    command(sheet, "N")
    assert current_id(sheet) == 32
    command(sheet, "?", "needle")
    assert current_id(sheet) == 3
    command(sheet, "n")
    assert current_id(sheet) == 60
    command(sheet, "N")
    assert current_id(sheet) == 3
    command(sheet, "/", "nothing-matches-this")
    assert current_id(sheet) == 3
    assert ids(sheet) == list(range(5))


def test_all_column_search_sees_json_honors_visibility_and_quotes(database):
    _, _, open_sheet = database
    sheet = open_sheet()
    command(sheet, "g/", 'hint":"needle')
    assert current_id(sheet) == 48
    assert sheet.cursorCol.ibis_name == "extra"
    sheet.cursorCol.hide()
    vd.clearCaches()
    command(sheet, "g/", 'hint":"needle')
    assert current_id(sheet) == 48
    assert sheet._db_hits is None
    column(sheet, 'a"b')
    command(sheet, "/", "O'Reilly")
    assert current_id(sheet) == 55
    assert sheet.cursorCol.ibis_name == 'a"b'


def test_counted_filter_preserves_csv_style_selection_and_original_sheet(database):
    _, _, open_sheet = database
    sheet = open_sheet()
    column(sheet, "msg")
    command(sheet, "|", "needle")
    assert ids(sheet) == list(range(5))
    assert sheet.countSelectedRows == 4
    assert [row[0] for row in sheet.selectedRows] == [3]
    wait(sheet.db_page(6))
    assert [row[0] for row in sheet.selectedRows] == [32]
    assert sheet.countSelectedRows == 4
    command(sheet, "g|", 'hint":"needle')
    assert sheet.countSelectedRows == 5
    command(sheet, '"')
    filtered = vd.activeSheet
    assert isinstance(filtered, DuckDBSheet)
    assert filtered is not sheet
    assert filtered.db_loaded_size == 5
    assert filtered.db_total == 5
    assert ids(filtered) == [3, 32, 42, 48, 60]
    column(filtered, "msg")
    command(filtered, "/", "noise")
    assert filtered._db_hits is None
    assert sheet.countSelectedRows == 5
    assert ids(sheet) == list(range(30, 35))
    command(sheet, "g\\", 'hint":"needle')
    assert sheet.countSelectedRows == 4
    command(sheet, "gu")
    assert sheet.countSelectedRows == 0
    command(sheet, "|", "missing")
    assert sheet.countSelectedRows == 0
    command(sheet, '"')
    assert vd.activeSheet.db_total == 0
    assert not vd.activeSheet.rows


def test_filter_counts_exceed_page_size_and_clear_or_undo(database):
    _, _, open_sheet = database
    sheet = open_sheet("events_view")
    column(sheet, "msg")
    command(sheet, "|", "noise")
    assert sheet.countSelectedRows > sheet.nRows
    command(sheet, '"')
    filtered = vd.activeSheet
    assert filtered.db_total == sheet.countSelectedRows
    assert filtered.db_has_next
    wait(filtered.db_page(1))
    assert len(filtered.rows) == 5
    assert all(row[2] == "noise" for row in filtered.rows)
    wait(sheet.db_where("event_id >= 40"))
    assert sheet.db_total == 25
    assert sheet.countSelectedRows == 0
    wait(sheet.db_where("(extra->>'hint') = 'needle'"))
    assert sheet.db_total == 1
    assert ids(sheet) == [48]
    wait(sheet.db_undo_filter())
    assert sheet.db_total == 25
    assert ids(sheet) == list(range(40, 45))
    wait(sheet.db_undo_filter(reset=True))
    assert sheet.db_total == 65
    assert ids(sheet) == list(range(5))


def test_null_equal_filter_and_empty_selection(database):
    _, _, open_sheet = database
    sheet = open_sheet()
    column(sheet, "msg")
    assert sheet.cursorRow[2] is None
    command(sheet, ",")
    assert sheet.countSelectedRows == 9
    command(sheet, '"')
    assert vd.activeSheet.db_total == 9
    assert all(row[2] is None for row in vd.activeSheet.rows)


def test_bad_queries_keep_the_old_state(database):
    _, _, open_sheet = database
    sheet = open_sheet()
    column(sheet, "msg")
    wait(sheet.db_regex_select("needle"))
    old_rows, old_query = sheet.rows, sheet.query
    bad = sheet.db_regex_select("(")
    vd.sync(bad)
    assert getattr(bad, "exception", None) is not None
    assert sheet.query is old_query and sheet.rows is old_rows
    assert sheet.countSelectedRows == 4 and not sheet._db_busy
    bad = sheet.db_where("nonexistent_column = 1")
    vd.sync(bad)
    assert getattr(bad, "exception", None) is not None
    assert sheet.query is old_query and sheet.rows is old_rows
    wait(sheet.db_where("event_id = 64"))
    assert ids(sheet) == [64]


def test_exec_sql_retains_explicit_order_and_limit(database):
    _, index, _ = database
    result = index.rawSql("SELECT * FROM events ORDER BY event_id DESC LIMIT 17")
    result.options.db_page_size = 5
    result.options.db_order_keys = ""
    vd.push(result)
    wait()
    assert isinstance(result, DuckDBSheet)
    assert ids(result) == [64, 63, 62, 61, 60]
    column(result, "msg")
    command(result, "g/", 'hint":"needle')
    assert current_id(result) == 48
    assert ids(result) == [49, 48]
    assert result.db_total == 17


@pytest.mark.parametrize("extension,contents", [
    ("csv", "id,msg\n0,noise\n2,needle\n1,other\n"),
    ("json", '[{"id":0,"msg":"noise"},{"id":2,"msg":"needle"},{"id":1,"msg":"other"}]'),
])
def test_csv_json_use_native_commands(tmp_path, extension, contents):
    file = tmp_path / f"plain.{extension}"
    file.write_text(contents, encoding="utf-8")
    sheet = vd.openSource(VdPath(str(file)))
    vd.push(sheet)
    wait()
    assert not isinstance(sheet, DuckDBSheet)
    assert sheet.nRows == 3
    assert not sheet.getCommand("db-count")
    assert "orderBy(" in sheet.getCommand("[").execstr
    assert "moveInputRegex(" in sheet.getCommand("/").execstr
    assert "db_regex_select" not in sheet.getCommand("g|").execstr
    assert "DuckDB" not in sheet.options.disp_rstatus_fmt
    column(sheet, "msg")
    command(sheet, "g|", "needle")
    assert sheet.nSelectedRows == 1
    command(sheet, "/", "needle")
    assert sheet.cursorRowIndex == 1
