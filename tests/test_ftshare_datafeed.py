"""FTShare 历史数据服务单元测试。"""

from datetime import datetime, timedelta, tzinfo
import threading

import pytest
import requests

from ftshare.exceptions import FtshareHTTPError
from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.object import BarData, HistoryRequest

from vnpy_ftshare import Datafeed
from vnpy_ftshare.ftshare_datafeed import (
    CHINA_TZ,
    MAX_RETRIES,
    AssetKind,
    FtshareDatafeed,
    ResolvedInstrument,
    infer_czce_year,
    parse_minutes,
    resolve_instrument,
    split_calendar_windows,
)


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> "FixedDateTime":
            return cls(2026, 12, 7, 10, tzinfo=CHINA_TZ).astimezone(tz)

    monkeypatch.setattr("vnpy_ftshare.ftshare_datafeed.datetime", FixedDateTime)


def to_millis(moment: datetime) -> int:
    """把测试里的北京时间转换成毫秒时间戳。"""
    return int(moment.timestamp() * 1000)


class FakeFtshareClient:
    """用于离线单测的 FTShare 假客户端。"""

    def __init__(self) -> None:
        """初始化调用记录与预设响应。"""
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.lock: threading.Lock = threading.Lock()
        self.responses: dict[str, list[object]] = {}

    def _record(
        self,
        name: str,
        params: dict[str, object],
    ) -> object:
        """记录一次调用并返回下一个预设响应。"""
        with self.lock:
            self.calls.append((name, params))
            queue: list[object] = self.responses.get(name, [])
            if queue:
                item: object = queue.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item
        return []

    def stock_candlesticks(self, **kwargs: object) -> object:
        """模拟股票历史日 K。"""
        return self._record("stock_candlesticks", kwargs)

    def stock_minutes(self, **kwargs: object) -> object:
        """模拟股票历史分钟 K。"""
        return self._record("stock_minutes", kwargs)

    def stock_realtime_minute_kline(self, **kwargs: object) -> object:
        """模拟股票实时分钟 K。"""
        return self._record("stock_realtime_minute_kline", kwargs)

    def etf_candlesticks(self, **kwargs: object) -> object:
        """模拟 ETF 历史日 K。"""
        return self._record("etf_candlesticks", kwargs)

    def index_candlesticks(self, **kwargs: object) -> object:
        """模拟指数历史日 K。"""
        return self._record("index_candlesticks", kwargs)

    def convertible_bond_candlesticks(self, **kwargs: object) -> object:
        """模拟可转债历史日 K。"""
        return self._record("convertible_bond_candlesticks", kwargs)

    def futures_daily_kline(self, **kwargs: object) -> object:
        """模拟期货日 K。"""
        return self._record("futures_daily_kline", kwargs)

    def futures_minutes_single(self, **kwargs: object) -> object:
        """模拟期货单合约历史分钟 K。"""
        return self._record("futures_minutes_single", kwargs)

    def futures_minutes_realtime(self, **kwargs: object) -> object:
        """模拟期货实时分钟 K。"""
        return self._record("futures_minutes_realtime", kwargs)

    def nth_trade_date(self, **kwargs: object) -> object:
        """模拟交易日探活接口。"""
        return self._record("nth_trade_date", kwargs)


def _make_feed(
    monkeypatch: pytest.MonkeyPatch,
    fake_client: FakeFtshareClient,
) -> FtshareDatafeed:
    """构造已初始化并注入假客户端的 FtshareDatafeed。"""
    monkeypatch.setattr(
        "vnpy_ftshare.ftshare_datafeed.ft.market_api",
        lambda **kwargs: fake_client,
    )
    feed: FtshareDatafeed = Datafeed()
    feed.password = "test-key"
    feed.inited = True
    return feed


@pytest.mark.parametrize(
    ("symbol", "exchange", "expected_kind", "expected_symbol"),
    [
        ("600036", Exchange.SSE, AssetKind.STOCK, "600036.SH"),
        ("000001", Exchange.SZSE, AssetKind.STOCK, "000001.SZ"),
        ("920000", Exchange.BSE, AssetKind.STOCK, "920000.BJ"),
        ("510300", Exchange.SSE, AssetKind.ETF, "510300.SH"),
        ("158000", Exchange.SZSE, AssetKind.ETF, "158000.SZ"),
        ("000300", Exchange.SSE, AssetKind.INDEX, "000300.SH"),
        ("399001", Exchange.SZSE, AssetKind.INDEX, "399001.SZ"),
        ("899050", Exchange.BSE, AssetKind.INDEX, "899050.BJ"),
        ("113042", Exchange.SSE, AssetKind.CONVERTIBLE_BOND, "113042.SH"),
        ("123107", Exchange.SZSE, AssetKind.CONVERTIBLE_BOND, "123107.SZ"),
        ("rb2612", Exchange.SHFE, AssetKind.FUTURES, "rb2612"),
        ("rb9999", Exchange.SHFE, AssetKind.FUTURES, "rb9999"),
        ("AP612", Exchange.CZCE, AssetKind.FUTURES, "AP2612"),
    ],
)
def test_resolve_instrument(
    symbol: str,
    exchange: Exchange,
    expected_kind: AssetKind,
    expected_symbol: str,
) -> None:
    """验证各品种代码与交易所的路由结果。"""
    start: datetime = datetime(2026, 1, 1, tzinfo=CHINA_TZ)
    end: datetime = datetime(2026, 11, 25, tzinfo=CHINA_TZ)
    resolved: ResolvedInstrument | None = resolve_instrument(
        symbol,
        exchange,
        start,
        end,
    )
    assert resolved is not None
    assert resolved.kind == expected_kind
    assert resolved.ft_symbol == expected_symbol


def test_unsupported_symbol_and_interval_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证不支持的代码与周期时的错误提示。"""
    fake: FakeFtshareClient = FakeFtshareClient()
    feed: FtshareDatafeed = _make_feed(monkeypatch, fake)

    logs_symbol: list[str] = []
    req_bad_sym: HistoryRequest = HistoryRequest(
        symbol="AAPL",
        exchange=Exchange.NYSE,
        start=datetime(2026, 11, 1, tzinfo=CHINA_TZ),
        end=datetime(2026, 11, 10, tzinfo=CHINA_TZ),
        interval=Interval.DAILY,
    )
    assert feed.query_bar_history(req_bad_sym, logs_symbol.append) == []
    assert logs_symbol == ["FTShare查询K线数据失败：不支持的合约代码AAPL.NYSE"]

    logs_interval: list[str] = []
    req_bad_intv: HistoryRequest = HistoryRequest(
        symbol="600036",
        exchange=Exchange.SSE,
        start=datetime(2026, 11, 1, tzinfo=CHINA_TZ),
        end=datetime(2026, 11, 10, tzinfo=CHINA_TZ),
        interval=Interval.HOUR,
    )
    assert feed.query_bar_history(req_bad_intv, logs_interval.append) == []
    assert logs_interval == ["FTShare查询K线数据失败：不支持的时间周期1h"]
    assert fake.calls == []


def test_futures_dominant_minute_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证期货 9999 主连 1 分钟查询直接走期货分钟链路。"""
    fake: FakeFtshareClient = FakeFtshareClient()
    feed: FtshareDatafeed = _make_feed(monkeypatch, fake)

    bar_dt: datetime = datetime(2026, 11, 2, 9, 0, tzinfo=CHINA_TZ)
    fake.responses["futures_minutes_single"] = [
        [
            {
                "datetime": to_millis(bar_dt),
                "open": 3028.0,
                "high": 3029.0,
                "low": 3027.0,
                "close": 3027.0,
                "volume": 2366,
                "amount": 71642940.0,
                "open_interest": 1540126.0,
            }
        ]
    ]

    req: HistoryRequest = HistoryRequest(
        symbol="rb9999",
        exchange=Exchange.SHFE,
        start=datetime(2026, 11, 2, 9, 0, tzinfo=CHINA_TZ),
        end=datetime(2026, 11, 2, 15, 0, tzinfo=CHINA_TZ),
        interval=Interval.MINUTE,
    )
    bars: list[BarData] = feed.query_bar_history(req)
    assert len(bars) == 1
    assert bars[0].symbol == "rb9999"
    assert bars[0].datetime == bar_dt
    assert bars[0].open_interest == 1540126.0
    call_name, call_kwargs = fake.calls[0]
    assert call_name == "futures_minutes_single"
    assert call_kwargs["symbol"] == "rb9999"
    assert "rule_version" not in call_kwargs


def test_stock_minute_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证股票分钟字段解析。"""
    fake: FakeFtshareClient = FakeFtshareClient()
    feed: FtshareDatafeed = _make_feed(monkeypatch, fake)

    bar_open_ms: int = to_millis(datetime(2026, 11, 20, 9, 30, tzinfo=CHINA_TZ))
    bar_end_ms: int = to_millis(datetime(2026, 11, 20, 9, 31, tzinfo=CHINA_TZ))
    fake.responses["stock_minutes"] = [
        [
            {
                "open": "43.7700",
                "high": "43.8900",
                "low": "43.6200",
                "close": "43.6500",
                "volume": 8353200,
                "turnover": "365500802.1000",
                "ts_millis_open": bar_open_ms,
                "ts_millis": bar_end_ms,
            }
        ]
    ]

    req_min: HistoryRequest = HistoryRequest(
        symbol="600036",
        exchange=Exchange.SSE,
        start=datetime(2026, 11, 20, 9, 0, tzinfo=CHINA_TZ),
        end=datetime(2026, 11, 20, 15, 0, tzinfo=CHINA_TZ),
        interval=Interval.MINUTE,
    )
    bars: list[BarData] = feed.query_bar_history(req_min)
    assert len(bars) == 1
    bar: BarData = bars[0]
    assert bar.symbol == "600036"
    assert bar.exchange == Exchange.SSE
    assert bar.gateway_name == "FTSHARE"
    assert bar.datetime == datetime(2026, 11, 20, 9, 30, tzinfo=CHINA_TZ)
    assert bar.open_price == 43.77
    assert bar.close_price == 43.65
    assert bar.volume == 8353200.0
    assert bar.turnover == 365500802.1
    assert "adjust_kind" not in fake.calls[0][1]
    assert "limit" not in fake.calls[0][1]
    assert req_min.end is not None
    assert fake.calls[0][1]["since_ts_millis"] == to_millis(
        req_min.start + timedelta(minutes=1)
    )
    assert fake.calls[0][1]["until_ts_millis"] == to_millis(
        req_min.end + timedelta(minutes=1)
    )


def test_futures_minute_split_and_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证期货分钟 3 天分段、开始时点不平移与 503 自动重试。"""
    monkeypatch.setattr("vnpy_ftshare.ftshare_datafeed.time_module.sleep", lambda _: None)
    # 固定单线程避免两窗口并发竞争同一响应队列导致测试顺序不稳定
    monkeypatch.setattr("vnpy_ftshare.ftshare_datafeed.MAX_WORKERS", 1)
    fake: FakeFtshareClient = FakeFtshareClient()
    feed: FtshareDatafeed = _make_feed(monkeypatch, fake)

    win1_open: int = to_millis(datetime(2026, 11, 2, 9, 0, tzinfo=CHINA_TZ))
    win2_open: int = to_millis(datetime(2026, 11, 5, 9, 0, tzinfo=CHINA_TZ))
    fake.responses["futures_minutes_single"] = [
        FtshareHTTPError(503, "https://example", "busy"),
        [
            {
                "datetime": win1_open,
                "open": 3051.0,
                "high": 3055.0,
                "low": 3048.0,
                "close": 3054.0,
                "volume": 100,
                "amount": 3052000.0,
                "open_interest": 5000.0,
            }
        ],
        [
            {
                "datetime": win2_open,
                "open": 3060.0,
                "high": 3065.0,
                "low": 3058.0,
                "close": 3062.0,
                "volume": 200,
                "amount": 6120000.0,
                "open_interest": 5100.0,
            }
        ],
    ]

    req_end: datetime = datetime(2026, 11, 5, 15, 0, tzinfo=CHINA_TZ)
    req: HistoryRequest = HistoryRequest(
        symbol="rb2612",
        exchange=Exchange.SHFE,
        start=datetime(2026, 11, 1, 0, 0, tzinfo=CHINA_TZ),
        end=req_end,
        interval=Interval.MINUTE,
    )
    bars: list[BarData] = feed.query_bar_history(req)
    assert len(bars) == 2
    assert bars[0].datetime == datetime(2026, 11, 2, 9, 0, tzinfo=CHINA_TZ)
    assert bars[1].datetime == datetime(2026, 11, 5, 9, 0, tzinfo=CHINA_TZ)
    assert bars[0].turnover == 3052000.0
    assert bars[0].open_interest == 5000.0
    win1_end: int = to_millis(datetime(2026, 11, 3, 23, 59, 59, 999000, tzinfo=CHINA_TZ))
    assert [params["end"] for _, params in fake.calls] == [
        win1_end,
        win1_end,
        to_millis(req_end),
    ]


def test_futures_realtime_minute_keeps_open_timestamp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证期货历史与实时分钟合并时保持开始时点、按时间升序且历史优先。"""
    fake: FakeFtshareClient = FakeFtshareClient()
    feed: FtshareDatafeed = _make_feed(monkeypatch, fake)

    start: datetime = datetime(2026, 12, 7, 9, 0, tzinfo=CHINA_TZ)
    end: datetime = datetime(2026, 12, 7, 15, 0, tzinfo=CHINA_TZ)
    # 16:30 后历史分钟才覆盖当日，这里固定该时点以便同时合并历史与实时
    now: datetime = datetime(2026, 12, 7, 17, 0, tzinfo=CHINA_TZ)
    t_open: datetime = datetime(2026, 12, 7, 9, 0, tzinfo=CHINA_TZ)
    t_gap: datetime = datetime(2026, 12, 7, 9, 1, tzinfo=CHINA_TZ)
    t_dup: datetime = datetime(2026, 12, 7, 9, 2, tzinfo=CHINA_TZ)
    t_latest: datetime = datetime(2026, 12, 7, 14, 33, tzinfo=CHINA_TZ)

    fake.responses["futures_minutes_single"] = [
        [
            {
                "datetime": to_millis(t_open),
                "open": 3051.0,
                "high": 3055.0,
                "low": 3048.0,
                "close": 3054.0,
                "volume": 100,
                "amount": 3052000.0,
                "open_interest": 5000.0,
            },
            {
                "datetime": to_millis(t_dup),
                "open": 3055.0,
                "high": 3056.0,
                "low": 3054.0,
                "close": 3055.5,
                "volume": 80,
                "amount": 2444400.0,
                "open_interest": 5005.0,
            },
        ]
    ]
    fake.responses["futures_minutes_realtime"] = [
        [
            {
                "symbol": "rb2612",
                "items": [
                    {
                        "datetime": to_millis(t_gap),
                        "open": 3054.0,
                        "high": 3055.0,
                        "low": 3053.0,
                        "close": 3055.0,
                        "volume": 50,
                        "amount": 1527500.0,
                        "open_interest": 5002.0,
                    },
                    {
                        "datetime": to_millis(t_dup),
                        "open": 3055.0,
                        "high": 3056.0,
                        "low": 3054.0,
                        "close": 3999.0,
                        "volume": 80,
                        "amount": 2444400.0,
                        "open_interest": 5005.0,
                    },
                    {
                        "datetime": to_millis(t_latest),
                        "open": 3060.0,
                        "high": 3061.0,
                        "low": 3059.0,
                        "close": 3060.5,
                        "volume": 10,
                        "amount": 306050.0,
                        "open_interest": 5010.0,
                    },
                ],
            }
        ]
    ]

    req: HistoryRequest = HistoryRequest(
        symbol="rb2612",
        exchange=Exchange.SHFE,
        start=start,
        end=end,
        interval=Interval.MINUTE,
    )
    resolved: ResolvedInstrument | None = resolve_instrument(
        req.symbol,
        req.exchange,
        start,
        end,
    )
    assert resolved is not None
    bars: list[BarData] = feed.query_futures_minute_bars(
        req,
        resolved,
        start,
        end,
        now,
    )
    assert [bar.datetime for bar in bars] == [t_open, t_gap, t_dup, t_latest]
    assert bars[2].close_price == 3055.5
    assert [name for name, _ in fake.calls] == [
        "futures_minutes_single",
        "futures_minutes_realtime",
    ]


def test_futures_daily_dominant_uses_all_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证期货 9999 主连日 K 与普通期货一样使用全分页参数。"""
    fake: FakeFtshareClient = FakeFtshareClient()
    feed: FtshareDatafeed = _make_feed(monkeypatch, fake)

    fake.responses["futures_daily_kline"] = [
        [
            {
                "trade_date": 20261120,
                "open": 3036.0,
                "high": 3049.0,
                "low": 3028.0,
                "close": 3045.0,
                "volume": 591800,
                "amount": 17989918040.0,
                "open_interest": 1635148,
            }
        ]
    ]

    req: HistoryRequest = HistoryRequest(
        symbol="rb9999",
        exchange=Exchange.SHFE,
        start=datetime(2026, 11, 1, tzinfo=CHINA_TZ),
        end=datetime(2026, 11, 24, tzinfo=CHINA_TZ),
        interval=Interval.DAILY,
    )
    bars: list[BarData] = feed.query_bar_history(req)
    assert len(bars) == 1
    assert bars[0].datetime == datetime(2026, 11, 20, 0, 0, tzinfo=CHINA_TZ)
    call_name, call_kwargs = fake.calls[0]
    assert call_name == "futures_daily_kline"
    assert "rule_version" not in call_kwargs
    assert call_kwargs["all_pages"] is True
    assert call_kwargs["page_size"] == 500


def test_split_calendar_windows_non_overlapping() -> None:
    """验证自然日窗口切分不重叠且每段跨度不超过上限。"""
    start: datetime = datetime(2026, 11, 1, 9, 0, tzinfo=CHINA_TZ)
    end: datetime = datetime(2026, 11, 7, 15, 0, tzinfo=CHINA_TZ)
    windows: list[tuple[datetime, datetime]] = split_calendar_windows(start, end, 3)
    assert len(windows) == 3
    assert windows[0][0] == start
    assert windows[0][1].date().day == 3
    assert windows[1][0] == datetime(2026, 11, 4, 0, 0, tzinfo=CHINA_TZ)
    assert windows[1][1].date().day == 6
    assert windows[2][0] == datetime(2026, 11, 7, 0, 0, tzinfo=CHINA_TZ)
    assert windows[2][1] == end


@pytest.mark.parametrize("is_futures", [False, True])
def test_today_realtime_minutes_sorted_and_routed(
    monkeypatch: pytest.MonkeyPatch,
    is_futures: bool,
) -> None:
    """验证当日实时分钟会按时间升序返回且期货16:30前跳过历史接口。"""
    fake: FakeFtshareClient = FakeFtshareClient()
    feed: FtshareDatafeed = _make_feed(monkeypatch, fake)
    start: datetime = datetime(2026, 12, 7, 9, 35, tzinfo=CHINA_TZ)
    end: datetime = start + timedelta(minutes=1)
    symbol: str = "rb2701" if is_futures else "600036"
    exchange: Exchange = Exchange.SHFE if is_futures else Exchange.SSE
    realtime_method: str = (
        "futures_minutes_realtime" if is_futures else "stock_realtime_minute_kline"
    )
    time_key: str = "datetime" if is_futures else "ts_millis_open"
    turnover_key: str = "amount" if is_futures else "turnover"
    rows: list[dict[str, int | str]] = [
        {
            "open": "43.00",
            "high": "43.10",
            "low": "42.90",
            "close": "43.05",
            "volume": 1000,
            turnover_key: "43050.00",
            time_key: to_millis(start + timedelta(minutes=offset)),
        }
        for offset in (2, -1, 1, 0)
    ]
    fake.responses[realtime_method] = [[{"items": rows}]]

    request: HistoryRequest = HistoryRequest(
        symbol=symbol,
        exchange=exchange,
        start=start,
        end=end,
        interval=Interval.MINUTE,
    )
    bars: list[BarData] = feed.query_bar_history(request)
    assert [bar.datetime for bar in bars] == [
        start + timedelta(minutes=offset) for offset in (-1, 0, 1, 2)
    ]
    assert all(bar.turnover == 43050.0 for bar in bars)
    # 期货历史端在 16:30 前不接受当日请求。
    expected_calls: list[str] = [] if is_futures else ["stock_minutes"]
    assert [name for name, _ in fake.calls] == [*expected_calls, realtime_method]


def test_previous_trading_day_night_minutes(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证16:30前查询前一交易日夜盘时会补充调用实时接口。"""
    fake: FakeFtshareClient = FakeFtshareClient()
    feed: FtshareDatafeed = _make_feed(monkeypatch, fake)
    start: datetime = datetime(2026, 12, 4, 21, tzinfo=CHINA_TZ)
    morning: datetime = datetime(2026, 12, 7, 9, tzinfo=CHINA_TZ)
    rows: list[dict[str, int]] = [
        {
            "datetime": to_millis(moment),
            "open": 3000,
            "high": 3000,
            "low": 3000,
            "close": 3000,
            "volume": 1,
            "amount": 30000,
        }
        for moment in (start, morning)
    ]
    fake.responses["futures_minutes_realtime"] = [[{"items": rows}]]
    night_request: HistoryRequest = HistoryRequest(
        "rb2701", Exchange.SHFE, start, start + timedelta(minutes=5), Interval.MINUTE
    )

    assert [bar.datetime for bar in feed.query_bar_history(night_request)] == [
        start,
        morning,
    ]
    assert [name for name, _ in fake.calls] == [
        "futures_minutes_single",
        "futures_minutes_realtime",
    ]

    fake.calls.clear()
    day_request: HistoryRequest = HistoryRequest(
        "rb2701",
        Exchange.SHFE,
        datetime(2026, 12, 4, 14, tzinfo=CHINA_TZ),
        datetime(2026, 12, 4, 15, tzinfo=CHINA_TZ),
        Interval.MINUTE,
    )
    assert feed.query_bar_history(day_request) == []
    assert [name for name, _ in fake.calls] == ["futures_minutes_single"]


def test_init_probes_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 init 通过 nth_trade_date(n=1) 校验密钥。"""
    fake_ok: FakeFtshareClient = FakeFtshareClient()
    fake_ok.responses["nth_trade_date"] = [{"nth_trade_date": "2026-12-07"}]
    feed_ok: FtshareDatafeed = _make_feed(monkeypatch, fake_ok)
    feed_ok.inited = False

    logs_ok: list[str] = []
    assert feed_ok.init(logs_ok.append) is True
    assert feed_ok.inited is True
    assert logs_ok == []
    assert fake_ok.calls == [("nth_trade_date", {"n": 1})]

    fake_err: FakeFtshareClient = FakeFtshareClient()
    err: FtshareHTTPError = FtshareHTTPError(401, "https://example", "invalid api key")
    fake_err.responses["nth_trade_date"] = [err]
    feed_err: FtshareDatafeed = _make_feed(monkeypatch, fake_err)
    feed_err.inited = False

    logs_err: list[str] = []
    assert feed_err.init(logs_err.append) is False
    assert feed_err.inited is False
    assert logs_err == [f"FTShare数据服务初始化失败：{err}"]


@pytest.mark.parametrize(
    ("year_digit", "start_year", "end_year", "expected"),
    [
        (0, 2029, 2030, 30),
        (6, 2020, 2021, 26),
    ],
)
def test_infer_czce_year(
    year_digit: int,
    start_year: int,
    end_year: int,
    expected: int,
) -> None:
    assert infer_czce_year(year_digit, start_year, end_year) == expected


def test_security_daily_bars_split_and_parse(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证证券日K查询起止补全到当天00:00和23:59:59，并解析为00:00。"""
    monkeypatch.setattr("vnpy_ftshare.ftshare_datafeed.MAX_WORKERS", 1)
    fake: FakeFtshareClient = FakeFtshareClient()
    feed: FtshareDatafeed = _make_feed(monkeypatch, fake)

    day1: datetime = datetime(2024, 1, 2, 15, 0, tzinfo=CHINA_TZ)
    day2: datetime = datetime(2025, 2, 28, 15, 0, tzinfo=CHINA_TZ)
    fake.responses["stock_candlesticks"] = [
        [
            {
                "ts_millis": to_millis(day1),
                "open": "28.10",
                "high": "28.50",
                "low": "27.90",
                "close": "28.30",
                "volume": 100000,
                "turnover": "2820000.00",
            }
        ],
        [
            {
                "ts_millis": to_millis(day2),
                "open": "41.00",
                "high": "41.60",
                "low": "40.80",
                "close": "41.20",
                "volume": 200000,
                "turnover": "8240000.00",
            }
        ],
    ]

    req: HistoryRequest = HistoryRequest(
        symbol="600036",
        exchange=Exchange.SSE,
        start=datetime(2024, 1, 1, 16, 0, tzinfo=CHINA_TZ),
        end=datetime(2025, 3, 1, 0, 0, tzinfo=CHINA_TZ),
        interval=Interval.DAILY,
    )
    bars: list[BarData] = feed.query_bar_history(req)
    assert [bar.datetime for bar in bars] == [
        datetime(2024, 1, 2, tzinfo=CHINA_TZ),
        datetime(2025, 2, 28, tzinfo=CHINA_TZ),
    ]
    assert bars[0].open_price == 28.1
    assert bars[0].turnover == 2820000.0
    assert bars[0].open_interest == 0.0
    assert len(fake.calls) == 2
    assert all(
        name == "stock_candlesticks"
        and params["symbol"] == "600036.SH"
        and params["interval_unit"] == "day"
        for name, params in fake.calls
    )
    assert fake.calls[0][1]["since_ts_millis"] == to_millis(
        datetime(2024, 1, 1, 0, 0, tzinfo=CHINA_TZ)
    )
    assert fake.calls[1][1]["until_ts_millis"] == to_millis(
        datetime(2025, 3, 1, 23, 59, 59, 999000, tzinfo=CHINA_TZ)
    )


def test_parse_minutes_ignores_none_open_interest() -> None:
    dt: datetime = datetime(2026, 11, 20, 9, 30, tzinfo=CHINA_TZ)
    req: HistoryRequest = HistoryRequest(
        symbol="600036",
        exchange=Exchange.SSE,
        start=dt,
        end=dt,
        interval=Interval.MINUTE,
    )
    bars: list[BarData] = parse_minutes(
        req,
        [
            {
                "ts_millis_open": to_millis(dt),
                "open": "43.77",
                "high": "43.89",
                "low": "43.62",
                "close": "43.65",
                "volume": 1000,
                "turnover": "43650.00",
                "open_interest": None,
            }
        ],
        "ts_millis_open",
        "turnover",
    )
    assert len(bars) == 1
    assert bars[0].open_interest == 0.0


def test_call_api_error_handling_and_retry_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("vnpy_ftshare.ftshare_datafeed.time_module.sleep", lambda _: None)

    fake_400: FakeFtshareClient = FakeFtshareClient()
    fake_400.responses["futures_daily_kline"] = [
        FtshareHTTPError(400, "https://example", "bad request")
    ]
    feed_400: FtshareDatafeed = _make_feed(monkeypatch, fake_400)
    with pytest.raises(FtshareHTTPError):
        feed_400.call_api("futures_daily_kline", symbol="rb2612")
    assert len(fake_400.calls) == 1

    fake_503: FakeFtshareClient = FakeFtshareClient()
    fake_503.responses["futures_daily_kline"] = [
        FtshareHTTPError(503, "https://example", "busy")
        for _ in range(MAX_RETRIES + 1)
    ]
    feed_503: FtshareDatafeed = _make_feed(monkeypatch, fake_503)
    with pytest.raises(FtshareHTTPError):
        feed_503.call_api("futures_daily_kline", symbol="rb2612")
    assert len(fake_503.calls) == MAX_RETRIES + 1

    fake_net: FakeFtshareClient = FakeFtshareClient()
    fake_net.responses["futures_daily_kline"] = [
        requests.ConnectionError("timeout")
        for _ in range(MAX_RETRIES + 1)
    ]
    feed_net: FtshareDatafeed = _make_feed(monkeypatch, fake_net)
    with pytest.raises(requests.ConnectionError):
        feed_net.call_api("futures_daily_kline", symbol="rb2612")
    assert len(fake_net.calls) == MAX_RETRIES + 1


def test_fetch_windows_aborts_on_worker_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("vnpy_ftshare.ftshare_datafeed.MAX_WORKERS", 1)
    fake: FakeFtshareClient = FakeFtshareClient()
    feed: FtshareDatafeed = _make_feed(monkeypatch, fake)

    win1_open: int = to_millis(datetime(2026, 11, 2, 9, 0, tzinfo=CHINA_TZ))
    fake.responses["futures_minutes_single"] = [
        [
            {
                "datetime": win1_open,
                "open": 3051.0,
                "high": 3055.0,
                "low": 3048.0,
                "close": 3054.0,
                "volume": 100,
                "amount": 3052000.0,
                "open_interest": 5000.0,
            }
        ],
        FtshareHTTPError(400, "https://example", "window failed"),
    ]
    req: HistoryRequest = HistoryRequest(
        symbol="rb2612",
        exchange=Exchange.SHFE,
        start=datetime(2026, 11, 1, 0, 0, tzinfo=CHINA_TZ),
        end=datetime(2026, 11, 5, 15, 0, tzinfo=CHINA_TZ),
        interval=Interval.MINUTE,
    )
    with pytest.raises(FtshareHTTPError):
        feed.query_bar_history(req)
    assert len(fake.calls) == 2

