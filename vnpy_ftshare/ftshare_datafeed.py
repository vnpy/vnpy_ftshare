"""FTShare历史数据服务。"""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from enum import Enum
import random
import threading
import time as time_module
from typing import Any, cast

import ftshare as ft
from ftshare.client import FtshareClient
from ftshare.exceptions import FtshareHTTPError
import requests

from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.datafeed import BaseDatafeed
from vnpy.trader.object import BarData, HistoryRequest, TickData
from vnpy.trader.setting import SETTINGS
from vnpy.trader.utility import ZoneInfo, round_to


SUPPORTED_INTERVALS: set[Interval] = {
    Interval.MINUTE,
    Interval.DAILY,
}

FUTURES_EXCHANGES: set[Exchange] = {
    Exchange.CFFEX,
    Exchange.SHFE,
    Exchange.CZCE,
    Exchange.DCE,
    Exchange.INE,
    Exchange.GFEX,
}

SECURITY_EXCHANGE_SUFFIX: dict[Exchange, str] = {
    Exchange.SSE: "SH",
    Exchange.SZSE: "SZ",
    Exchange.BSE: "BJ",
}


class AssetKind(Enum):
    """FTShare资产类别枚举。"""

    STOCK = "stock"
    ETF = "etf"
    INDEX = "index"
    CONVERTIBLE_BOND = "cb"
    FUTURES = "futures"


# 沪深京证券代码前缀路由表：按交易所区分股票、ETF、指数与可转债接口
SECURITY_PREFIX_RULES: dict[Exchange, list[tuple[AssetKind, list[str]]]] = {
    Exchange.SSE: [
        (AssetKind.INDEX, ["000", "931", "950", "H50"]),
        (AssetKind.STOCK, ["600", "601", "603", "605", "688", "689", "900"]),
        (AssetKind.ETF, ["51", "52", "53", "55", "56", "58"]),
        (AssetKind.CONVERTIBLE_BOND, ["110", "111", "113", "118"]),
    ],
    Exchange.SZSE: [
        (AssetKind.INDEX, ["399", "931"]),
        (AssetKind.STOCK, ["000", "001", "002", "003", "200", "300", "301", "302"]),
        (AssetKind.ETF, ["158", "159"]),
        (AssetKind.CONVERTIBLE_BOND, ["123", "127", "128"]),
    ],
    Exchange.BSE: [
        (AssetKind.INDEX, ["899"]),
        (AssetKind.STOCK, ["43", "83", "87", "88", "92"]),
    ],
}

# 证券类别到FTShare SDK接口名映射
SECURITY_DAILY_METHODS: dict[AssetKind, str] = {
    AssetKind.STOCK: "stock_candlesticks",
    AssetKind.ETF: "etf_candlesticks",
    AssetKind.INDEX: "index_candlesticks",
    AssetKind.CONVERTIBLE_BOND: "convertible_bond_candlesticks",
}

SECURITY_MINUTE_METHODS: dict[AssetKind, str] = {
    AssetKind.STOCK: "stock_minutes",
    AssetKind.ETF: "etf_minutes",
    AssetKind.INDEX: "index_minutes",
    AssetKind.CONVERTIBLE_BOND: "convertible_bond_minute_candlesticks",
}

SECURITY_REALTIME_METHODS: dict[AssetKind, str] = {
    AssetKind.STOCK: "stock_realtime_minute_kline",
    AssetKind.ETF: "etf_realtime_minute_kline",
    AssetKind.INDEX: "index_realtime_minute_kline",
    AssetKind.CONVERTIBLE_BOND: "convertible_bond_realtime_minute_kline",
}

REQUEST_TIMEOUT: float = 60.0
MAX_WORKERS: int = 8
MAX_RETRIES: int = 3
RETRY_STATUS_CODES: set[int] = {429, 502, 503, 504}

# 单次历史查询自然日跨度上限（低于服务端3天、30天与12个月限制）
FUTURES_MINUTE_WINDOW_DAYS: int = 3
SECURITY_MINUTE_WINDOW_DAYS: int = 29
SECURITY_DAILY_WINDOW_DAYS: int = 360
FUTURES_MINUTE_LIMIT: int = 10000
FUTURES_DAILY_PAGE_SIZE: int = 500

# 期货历史分钟在16:30前不可查当日数据
FUTURES_HISTORY_READY_TIME: time = time(16, 30)
FUTURES_NIGHT_OPEN: time = time(21)

CHINA_TZ: ZoneInfo = ZoneInfo("Asia/Shanghai")


@dataclass(frozen=True)
class ResolvedInstrument:
    """解析后的FTShare标的信息。"""

    kind: AssetKind
    ft_symbol: str


def to_china_tz(dt: datetime) -> datetime:
    """将datetime对象转换为CHINA_TZ时区。"""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=CHINA_TZ)
    dt = dt.astimezone(CHINA_TZ)
    return dt


def infer_czce_year(year_digit: int, start_year: int, end_year: int) -> int:
    """根据查询年份区间推断郑商所三位合约对应的两位年份。"""
    candidates: list[int] = []
    for year in range(start_year, end_year + 3):
        if year % 10 == year_digit:
            candidates.append(year)

    if not candidates:
        base_decade: int = (end_year // 10) * 10
        candidates = [
            base_decade - 10 + year_digit,
            base_decade + year_digit,
            base_decade + 10 + year_digit,
        ]

    # 距离end_year相同时优先取较近年份
    best_year: int = min(candidates, key=lambda y: (abs(y - end_year), -y))
    return best_year % 100


def classify_security(exchange: Exchange, code: str) -> AssetKind | None:
    """根据交易所与6位代码前缀判定沪深京证券资产类别。"""
    rules: list[tuple[AssetKind, list[str]]] = SECURITY_PREFIX_RULES.get(exchange, [])
    for kind, prefixes in rules:
        # 非指数证券要求纯数字代码（上证H50系列指数含字母前缀）
        if kind != AssetKind.INDEX and not code.isdigit():
            continue
        for prefix in prefixes:
            if code.startswith(prefix):
                return kind
    return None


def resolve_instrument(
    symbol: str,
    exchange: Exchange,
    start: datetime,
    end: datetime,
) -> ResolvedInstrument | None:
    """将VeighNa合约代码与交易所转换为FTShare标的信息。"""
    # 期货（含普通合约与9999主力连续）
    if exchange in FUTURES_EXCHANGES:
        first_digit: int = -1
        for idx, ch in enumerate(symbol):
            if ch.isdigit():
                first_digit = idx
                break

        if first_digit <= 0:
            return None

        product: str = symbol[:first_digit]
        suffix: str = symbol[first_digit:]
        if not product.isalpha() or not suffix.isdigit():
            return None

        # 郑商所三位年月合约按查询区间补全为四位年月
        if exchange == Exchange.CZCE and len(suffix) == 3:
            two_digit_year: int = infer_czce_year(int(suffix[0]), start.year, end.year)
            czce_symbol: str = f"{product}{two_digit_year:02d}{suffix[1:]}"
            return ResolvedInstrument(kind=AssetKind.FUTURES, ft_symbol=czce_symbol)

        if len(suffix) == 4:
            return ResolvedInstrument(kind=AssetKind.FUTURES, ft_symbol=symbol)

        return None

    # 沪深京证券（股票、ETF、指数、可转债）
    market_suffix: str | None = SECURITY_EXCHANGE_SUFFIX.get(exchange)
    if market_suffix is None:
        return None

    if len(symbol) != 6 or not symbol.isalnum():
        return None

    kind: AssetKind | None = classify_security(exchange, symbol)
    if kind is None:
        return None

    return ResolvedInstrument(kind=kind, ft_symbol=f"{symbol}.{market_suffix}")


def split_calendar_windows(
    start: datetime,
    end: datetime,
    max_days: int,
) -> list[tuple[datetime, datetime]]:
    """将[start, end]按北京时间自然日切分为互不重叠的闭区间窗口。"""
    windows: list[tuple[datetime, datetime]] = []
    cursor: datetime = start
    while cursor <= end:
        span_end_date: date = cursor.date() + timedelta(days=max_days - 1)
        span_end: datetime = datetime.combine(
            span_end_date, time(23, 59, 59, 999000), tzinfo=CHINA_TZ
        )
        if span_end >= end:
            windows.append((cursor, end))
            break

        windows.append((cursor, span_end))
        next_date: date = span_end_date + timedelta(days=1)
        cursor = datetime.combine(next_date, time.min, tzinfo=CHINA_TZ)

    return windows


def extract_realtime_rows(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """展开FTShare实时分钟接口的嵌套响应结构（[{symbol, items: [...]}]）。"""
    rows: list[dict[str, Any]] = []
    for entry in entries:
        items: list[dict[str, Any]] | None = entry.get("items")
        if isinstance(items, list):
            rows.extend(items)
    return rows


def parse_minutes(
    req: HistoryRequest,
    rows: list[dict[str, Any]],
    time_key: str,
    turnover_key: str,
) -> list[BarData]:
    """按开始时点字段把分钟原始行转换为VeighNa的1分钟K线。"""
    data: list[BarData] = []
    for row in rows:
        ts_ms: int = int(row[time_key])
        dt: datetime = datetime.fromtimestamp(ts_ms / 1000.0, tz=CHINA_TZ)
        open_interest: float = 0.0
        raw_open_interest: Any = row.get("open_interest")
        if raw_open_interest is not None:
            open_interest = float(raw_open_interest)
        bar: BarData = BarData(
            symbol=req.symbol,
            exchange=req.exchange,
            interval=Interval.MINUTE,
            datetime=dt,
            open_price=round_to(float(row["open"]), 0.000001),
            high_price=round_to(float(row["high"]), 0.000001),
            low_price=round_to(float(row["low"]), 0.000001),
            close_price=round_to(float(row["close"]), 0.000001),
            volume=float(row["volume"]),
            turnover=float(row[turnover_key]),
            open_interest=open_interest,
            gateway_name="FTSHARE",
        )
        data.append(bar)

    return data


def merge_minute_bars(
    history_bars: list[BarData],
    intraday_bars: list[BarData],
) -> list[BarData]:
    """合并历史分钟与当日实时分钟K线，历史已有的分钟不覆盖。"""
    bars: dict[datetime, BarData] = {}
    for bar in history_bars:
        bars[bar.datetime] = bar

    for bar in intraday_bars:
        if bar.datetime not in bars:
            bars[bar.datetime] = bar

    return [bars[dt] for dt in sorted(bars)]


class FtshareDatafeed(BaseDatafeed):
    """FTShare历史数据服务接口。"""

    def __init__(self) -> None:
        """读取数据服务密码，并标记尚未初始化。"""
        self.password: str = SETTINGS["datafeed.password"]

        self.inited: bool = False

        self.thread_local: threading.local = threading.local()

    def init(self, output: Callable = print) -> bool:
        """初始化FTShare数据服务。"""
        if self.inited:
            return True

        if not self.password:
            output("FTShare数据服务初始化失败：密码为空！")
            return False

        try:
            client: FtshareClient = self.get_client()
            # 尝试查询交易日，确认连接与密钥有效
            client.nth_trade_date(n=1)
        except Exception as ex:
            output(f"FTShare数据服务初始化失败：{ex}")
            return False

        self.inited = True
        return True

    def query_bar_history(
        self,
        req: HistoryRequest,
        output: Callable = print,
    ) -> list[BarData]:
        """查询K线数据（支持1分钟与日线，均返回不复权数据）。"""
        if not self.inited:
            n: bool = self.init(output)
            if not n:
                return []

        now: datetime = datetime.now(CHINA_TZ)
        start: datetime = to_china_tz(req.start)
        end: datetime = to_china_tz(cast(datetime, req.end))

        # 检查合约代码是否在支持的品种范围内
        resolved: ResolvedInstrument | None = resolve_instrument(
            req.symbol, req.exchange, start, end
        )
        if resolved is None:
            output(f"FTShare查询K线数据失败：不支持的合约代码{req.vt_symbol}")
            return []

        # 检查时间周期
        interval: Interval = cast(Interval, req.interval)
        if interval not in SUPPORTED_INTERVALS:
            output(f"FTShare查询K线数据失败：不支持的时间周期{interval.value}")
            return []

        # 按周期与标的类型分发到对应查询方法
        if interval == Interval.DAILY:
            if resolved.kind == AssetKind.FUTURES:
                return self.query_futures_daily_bars(req, resolved, start, end)
            return self.query_security_daily_bars(req, resolved, start, end)

        if resolved.kind == AssetKind.FUTURES:
            return self.query_futures_minute_bars(req, resolved, start, end, now)
        return self.query_security_minute_bars(req, resolved, start, end, now)

    def query_tick_history(
        self,
        req: HistoryRequest,
        output: Callable = print,
    ) -> list[TickData]:
        """FTShare不提供Tick历史数据。"""
        return []

    def query_futures_daily_bars(
        self,
        req: HistoryRequest,
        resolved: ResolvedInstrument,
        start: datetime,
        end: datetime,
    ) -> list[BarData]:
        """查询期货（含9999主连）历史日K数据。"""
        rows: list[dict[str, Any]] = self.call_api(
            "futures_daily_kline",
            symbol=resolved.ft_symbol,
            start_date=start.strftime("%Y%m%d"),
            end_date=end.strftime("%Y%m%d"),
            all_pages=True,
            page_size=FUTURES_DAILY_PAGE_SIZE,
            as_dataframe=False,
        )

        data: list[BarData] = []
        for row in rows:
            trade_date_int: int = int(row["trade_date"])
            bar_date: date = datetime.strptime(str(trade_date_int), "%Y%m%d").date()
            bar: BarData = BarData(
                symbol=req.symbol,
                exchange=req.exchange,
                interval=Interval.DAILY,
                datetime=datetime.combine(bar_date, time.min, tzinfo=CHINA_TZ),
                open_price=round_to(float(row["open"]), 0.000001),
                high_price=round_to(float(row["high"]), 0.000001),
                low_price=round_to(float(row["low"]), 0.000001),
                close_price=round_to(float(row["close"]), 0.000001),
                volume=float(row["volume"]),
                turnover=float(row["amount"]),
                open_interest=float(row["open_interest"]),
                gateway_name="FTSHARE",
            )
            data.append(bar)

        return data

    def query_security_daily_bars(
        self,
        req: HistoryRequest,
        resolved: ResolvedInstrument,
        start: datetime,
        end: datetime,
    ) -> list[BarData]:
        """查询沪深京证券历史日K数据。"""
        # FTShare证券日K原始时间戳在15:00，查询起止扩展到当天00:00和23:59:59，避免漏掉首尾日
        day_start: datetime = datetime.combine(start.date(), time.min, tzinfo=CHINA_TZ)
        day_end: datetime = datetime.combine(
            end.date(), time(23, 59, 59, 999000), tzinfo=CHINA_TZ
        )
        # 服务端证券日K单次限制12个自然月，按360自然日切分并发拉取
        method_name: str = SECURITY_DAILY_METHODS[resolved.kind]
        windows: list[tuple[datetime, datetime]] = split_calendar_windows(
            day_start, day_end, SECURITY_DAILY_WINDOW_DAYS
        )

        def fetch_window(window: tuple[datetime, datetime]) -> list[dict[str, Any]]:
            win_start, win_end = window
            return self.call_api(
                method_name,
                symbol=resolved.ft_symbol,
                interval_unit="day",
                since_ts_millis=int(win_start.timestamp() * 1000),
                until_ts_millis=int(win_end.timestamp() * 1000),
                as_dataframe=False,
            )

        data: list[BarData] = []
        for row in self.fetch_windows(windows, fetch_window):
            ts_ms: int = int(row["ts_millis"])
            bar_date: date = datetime.fromtimestamp(ts_ms / 1000.0, tz=CHINA_TZ).date()
            bar: BarData = BarData(
                symbol=req.symbol,
                exchange=req.exchange,
                interval=Interval.DAILY,
                datetime=datetime.combine(bar_date, time.min, tzinfo=CHINA_TZ),
                open_price=round_to(float(row["open"]), 0.000001),
                high_price=round_to(float(row["high"]), 0.000001),
                low_price=round_to(float(row["low"]), 0.000001),
                close_price=round_to(float(row["close"]), 0.000001),
                volume=float(row["volume"]),
                turnover=float(row["turnover"]),
                open_interest=0.0,
                gateway_name="FTSHARE",
            )
            data.append(bar)

        return data

    def query_futures_minute_bars(
        self,
        req: HistoryRequest,
        resolved: ResolvedInstrument,
        start: datetime,
        end: datetime,
        now: datetime,
    ) -> list[BarData]:
        """查询期货1分钟K线，结束时间覆盖今日时自动补充当日实时分钟。"""
        history_bars: list[BarData] = self.query_futures_history_minutes(
            req, resolved, start, end, now
        )

        if end.date() < now.date():
            # 当前交易日的夜盘最早始于上周五21:00（周一/周日）或前一日21:00
            lookback_days: int = {0: 3, 6: 2}.get(now.weekday(), 1)
            night_start: datetime = datetime.combine(
                now.date() - timedelta(days=lookback_days),
                FUTURES_NIGHT_OPEN,
                tzinfo=CHINA_TZ,
            )
            if end < night_start:
                return history_bars

        intraday_bars: list[BarData] = self.query_futures_intraday_minutes(
            req, resolved
        )
        return merge_minute_bars(history_bars, intraday_bars)

    def query_futures_history_minutes(
        self,
        req: HistoryRequest,
        resolved: ResolvedInstrument,
        start: datetime,
        end: datetime,
        now: datetime,
    ) -> list[BarData]:
        """查询期货历史1分钟K线。"""
        # 期货接口与VeighNa均使用K线开始时点，历史查询截止时间直接对齐end
        hist_end: datetime = end

        # 16:30前期货历史分钟接口禁止查询当日自然日，历史窗口截断到昨日末尾
        today: date = now.date()
        if now.time() < FUTURES_HISTORY_READY_TIME and hist_end.date() >= today:
            yesterday: date = today - timedelta(days=1)
            hist_end = datetime.combine(
                yesterday, time(23, 59, 59, 999000), tzinfo=CHINA_TZ
            )

        # 服务端期货分钟单次限制3天，按3自然日切分并发拉取
        windows: list[tuple[datetime, datetime]] = split_calendar_windows(
            start, hist_end, FUTURES_MINUTE_WINDOW_DAYS
        )

        def fetch_window(window: tuple[datetime, datetime]) -> list[dict[str, Any]]:
            win_start, win_end = window
            return self.call_api(
                "futures_minutes_single",
                symbol=resolved.ft_symbol,
                interval="1min",
                start=int(win_start.timestamp() * 1000),
                end=int(win_end.timestamp() * 1000),
                limit=FUTURES_MINUTE_LIMIT,
                as_dataframe=False,
            )

        rows: list[dict[str, Any]] = self.fetch_windows(windows, fetch_window)
        return parse_minutes(req, rows, "datetime", "amount")

    def query_futures_intraday_minutes(
        self,
        req: HistoryRequest,
        resolved: ResolvedInstrument,
    ) -> list[BarData]:
        """查询期货当日实时1分钟K线。"""
        entries: list[dict[str, Any]] = self.call_api(
            "futures_minutes_realtime",
            symbols=resolved.ft_symbol,
            as_dataframe=False,
        )
        rows: list[dict[str, Any]] = extract_realtime_rows(entries)
        return parse_minutes(req, rows, "datetime", "amount")

    def query_security_minute_bars(
        self,
        req: HistoryRequest,
        resolved: ResolvedInstrument,
        start: datetime,
        end: datetime,
        now: datetime,
    ) -> list[BarData]:
        """查询沪深京证券1分钟K线，结束时间覆盖今日时自动补充当日实时分钟。"""
        history_bars: list[BarData] = self.query_security_history_minutes(
            req, resolved, start, end
        )

        if end.date() < now.date():
            return history_bars

        intraday_bars: list[BarData] = self.query_security_intraday_minutes(
            req, resolved
        )
        return merge_minute_bars(history_bars, intraday_bars)

    def query_security_history_minutes(
        self,
        req: HistoryRequest,
        resolved: ResolvedInstrument,
        start: datetime,
        end: datetime,
    ) -> list[BarData]:
        """查询沪深京证券历史1分钟K线。"""
        # 服务端证券分钟单次限制30天，按29自然日切分并发拉取
        # 证券历史接口按收盘时点过滤，VeighNa请求使用开始时点，需整体后移1分钟
        minute: timedelta = timedelta(minutes=1)
        method_name: str = SECURITY_MINUTE_METHODS[resolved.kind]
        windows: list[tuple[datetime, datetime]] = split_calendar_windows(
            start + minute, end + minute, SECURITY_MINUTE_WINDOW_DAYS
        )

        def fetch_window(window: tuple[datetime, datetime]) -> list[dict[str, Any]]:
            win_start, win_end = window
            return self.call_api(
                method_name,
                symbol=resolved.ft_symbol,
                interval_value=1,
                since_ts_millis=int(win_start.timestamp() * 1000),
                until_ts_millis=int(win_end.timestamp() * 1000),
                as_dataframe=False,
            )

        rows: list[dict[str, Any]] = self.fetch_windows(windows, fetch_window)
        return parse_minutes(req, rows, "ts_millis_open", "turnover")

    def query_security_intraday_minutes(
        self,
        req: HistoryRequest,
        resolved: ResolvedInstrument,
    ) -> list[BarData]:
        """查询沪深京证券当日实时1分钟K线。"""
        method_name: str = SECURITY_REALTIME_METHODS[resolved.kind]
        entries: list[dict[str, Any]] = self.call_api(
            method_name,
            symbols=resolved.ft_symbol,
            as_dataframe=False,
        )
        rows: list[dict[str, Any]] = extract_realtime_rows(entries)
        return parse_minutes(req, rows, "ts_millis_open", "turnover")

    def get_client(self) -> FtshareClient:
        """获取当前线程独占的FtshareClient实例，避免多线程共享Session。"""
        client: FtshareClient | None = getattr(self.thread_local, "client", None)
        if client is None:
            client = ft.market_api(api_key=self.password, timeout=REQUEST_TIMEOUT)
            self.thread_local.client = client
        return client

    def call_api(self, method_name: str, **kwargs: Any) -> list[dict[str, Any]]:
        """调用当前线程客户端的指定接口，并对限流与临时网关错误做指数退避重试。"""
        attempt: int = 0
        while True:
            try:
                client: FtshareClient = self.get_client()
                method: Callable = getattr(client, method_name)
                rows: list[dict[str, Any]] = method(**kwargs)
                return rows
            except FtshareHTTPError as ex:
                should_retry: bool = (
                    ex.status_code in RETRY_STATUS_CODES
                    and attempt < MAX_RETRIES
                )
                if not should_retry:
                    raise
            except requests.RequestException:
                if attempt >= MAX_RETRIES:
                    raise

            # 指数退避叠加随机抖动，降低并发请求同时撞限流的概率
            backoff: float = 0.5 * (2 ** attempt) + random.uniform(0.0, 0.2)
            time_module.sleep(backoff)
            attempt += 1

    def fetch_windows(
        self,
        windows: list[tuple[datetime, datetime]],
        worker: Callable[[tuple[datetime, datetime]], list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        """
        按时间窗口拉取历史数据并按原顺序拼接。

        单窗口直接同步请求；多窗口使用线程池并发拉取，任意窗口失败即取消其余任务并报错。
        """
        if not windows:
            return []

        if len(windows) == 1:
            return worker(windows[0])

        worker_count: int = min(MAX_WORKERS, len(windows))
        rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures: list[Future[list[dict[str, Any]]]] = [
                executor.submit(worker, window) for window in windows
            ]
            try:
                for future in futures:
                    rows.extend(future.result())
            except Exception:
                # 任意分片最终失败时立即中止，避免返回静默缺段的历史数据
                for pending in futures:
                    pending.cancel()
                raise

        return rows
