from __future__ import annotations

"""Daily buy-signal fundamental review driven by authoritative web sources."""

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote_plus, urlparse

import pandas as pd
from bs4 import BeautifulSoup
from loguru import logger
from openai import OpenAI


ASPECTS: tuple[tuple[str, str], ...] = (
    ("macro_policy", "宏观与政策环境"),
    ("industry", "行业与赛道"),
    ("company_quality", "公司质地"),
    ("financials", "财务三张表"),
    ("valuation", "公司估值"),
    ("shareholder_analysis", "股东分析"),
    ("risks", "其他风险项"),
)
ASPECT_LABELS = dict(ASPECTS)
SHAREHOLDER_CATEGORIES = (
    "国家资金：中央汇金、证金公司、国有金融资本运营平台等",
    "地方资金：地方国资运营平台、城投平台、地方产业投资集团",
    "产业资本：控股股东、实控人及其一致行动人、战略产业股东",
    "养老与社保：社保基金、基本养老金、企业年金",
    "机构资金：公募基金、保险资金、券商资管、信托计划、私募基金",
    "外资与北上：QFII/RQFII、香港中央结算（沪股通/深股通）",
    "个人与一般法人：自然人股东和暂无法归入上述类别的一般法人",
)
AUTHORITATIVE_DOMAINS: dict[str, tuple[str, ...]] = {
    "macro_policy": (
        "stats.gov.cn",
        "pbc.gov.cn",
        "mof.gov.cn",
        "ndrc.gov.cn",
        "miit.gov.cn",
        "csrc.gov.cn",
        "gov.cn",
    ),
    "status": ("sse.com.cn", "szse.cn", "cninfo.com.cn", "csrc.gov.cn"),
    "status_history": ("cninfo.com.cn", "sse.com.cn", "szse.cn", "csrc.gov.cn"),
    "profile": ("cninfo.com.cn", "sse.com.cn", "szse.cn"),
    "industry": ("cninfo.com.cn", "sse.com.cn", "szse.cn", "gov.cn", "miit.gov.cn"),
    "company_quality": ("cninfo.com.cn", "sse.com.cn", "szse.cn"),
    "financials": ("cninfo.com.cn", "sse.com.cn", "szse.cn"),
    "valuation": ("sse.com.cn", "szse.cn", "cninfo.com.cn"),
    "index": ("csindex.com.cn", "sse.com.cn", "szse.cn", "cninfo.com.cn"),
    "shareholders": (
        "cninfo.com.cn",
        "sse.com.cn",
        "szse.cn",
        "csrc.gov.cn",
        "hkexnews.hk",
        "hkex.com.hk",
    ),
    "shareholder_households": (
        "cninfo.com.cn",
        "sse.com.cn",
        "szse.cn",
        "csrc.gov.cn",
        "hkexnews.hk",
        "hkex.com.hk",
    ),
    "shareholder_top_ten": (
        "cninfo.com.cn",
        "sse.com.cn",
        "szse.cn",
        "csrc.gov.cn",
        "hkexnews.hk",
        "hkex.com.hk",
    ),
    "shareholder_northbound": (
        "cninfo.com.cn",
        "sse.com.cn",
        "szse.cn",
        "csrc.gov.cn",
        "hkexnews.hk",
        "hkex.com.hk",
    ),
    "risks": ("csrc.gov.cn", "cninfo.com.cn", "sse.com.cn", "szse.cn"),
}

SearchFn = Callable[[str, tuple[str, ...], int], dict[str, Any]]
OperationCallback = Callable[[dict[str, Any]], None]
ContextFn = Callable[[str, pd.Timestamp, pd.DataFrame, dict[str, Any]], dict[str, Any]]
EvaluationFn = Callable[[str, pd.Timestamp, pd.DataFrame, dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class SearchSettings:
    """Runtime settings for internet search providers."""
    provider: str
    api_key: str | None
    max_results: int
    retry_attempts: int = 2
    retry_wait_seconds: float = 60.0


def resolve_evaluation_date(orders: pd.DataFrame, requested: str | None = None) -> pd.Timestamp:
    """Resolve the review day; by default use the latest order day."""
    if requested:
        return pd.Timestamp(requested).normalize()
    if orders.empty:
        raise ValueError("orders data is empty")
    buy_orders = orders[orders["side"] == "Buy"]
    if buy_orders.empty:
        raise ValueError("orders data contains no buy orders")
    return buy_orders["timestamp"].dt.normalize().max()


def select_daily_buys(orders: pd.DataFrame, evaluation_date: pd.Timestamp) -> pd.DataFrame:
    """Select only buy fills whose normalized timestamp is on the review day."""
    if orders.empty:
        return orders.copy()
    target = pd.Timestamp(evaluation_date).normalize()
    return orders[
        (orders["side"] == "Buy") & (orders["timestamp"].dt.normalize() == target)
    ].copy()


def default_search(settings: SearchSettings, query: str, domains: tuple[str, ...]) -> dict[str, Any]:
    """Call the configured provider and keep only whitelisted domains."""
    provider = settings.provider.lower()
    if provider == "auto":
        provider = "tavily" if settings.api_key else "duckduckgo"
    if provider == "tavily":
        if not settings.api_key:
            raise ValueError("Tavily search requires QRA_SEARCH_API_KEY or TAVILY_API_KEY")
        return _tavily_search(settings, query, domains)
    if provider == "duckduckgo":
        return _duckduckgo_search(query, domains, settings.max_results)
    raise ValueError(f"unsupported search provider: {settings.provider}")


def _tavily_search(settings: SearchSettings, query: str, domains: tuple[str, ...]) -> dict[str, Any]:
    import urllib.error
    import urllib.request

    payload = json.dumps(
        {
            "api_key": settings.api_key,
            "query": query,
            "search_depth": "advanced",
            "max_results": settings.max_results,
            "include_domains": list(domains),
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        "https://api.tavily.com/search",
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "qra-agent"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Tavily search failed: {exc}") from exc
    return {
        "results": [_compact_search_result(item, domains) for item in body.get("results", [])],
        "provider": "tavily",
    }


def _duckduckgo_search(query: str, domains: tuple[str, ...], max_results: int) -> dict[str, Any]:
    import urllib.error
    import urllib.request

    site_query = " OR ".join(f"site:{domain}" for domain in domains)
    request = urllib.request.Request(
        "https://html.duckduckgo.com/html/?q=" + quote_plus(f"{query} ({site_query})"),
        headers={"User-Agent": "Mozilla/5.0 (compatible; qra-agent)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            soup = BeautifulSoup(response.read().decode("utf-8", errors="replace"), "html.parser")
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"DuckDuckGo search failed: {exc}") from exc

    results: list[dict[str, Any]] = []
    for item in soup.select(".result"):
        link = item.select_one("a.result__a")
        snippet = item.select_one(".result__snippet")
        if link is None:
            continue
        title = link.get_text(" ", strip=True)
        url = _expand_ddg_link(link.get("href", ""))
        if not title or not url or not _is_allowed_domain(url, domains):
            continue
        results.append(
            {
                "title": title,
                "url": url,
                "snippet": snippet.get_text(" ", strip=True) if snippet else "",
                "domain": urlparse(url).hostname,
            }
        )
        if len(results) >= max_results:
            break
    return {"results": results, "provider": "duckduckgo"}


def _expand_ddg_link(href: str) -> str:
    from urllib.parse import parse_qs, unquote

    if href.startswith("//"):
        href = "https:" + href
    if "duckduckgo.com/l/" not in href and "duckduckgo.com/l/" not in href:
        return href
    parsed = urlparse(href)
    query_values = parse_qs(parsed.query)
    return unquote(query_values.get("uddg", [href])[0])


def _is_allowed_domain(url: str, domains: tuple[str, ...]) -> bool:
    hostname = urlparse(url).hostname
    if not hostname:
        return False
    hostname = hostname.lower().removeprefix("www.")
    return any(hostname == domain or hostname.endswith("." + domain) for domain in domains)


def _compact_search_result(item: dict[str, Any], domains: tuple[str, ...]) -> dict[str, Any]:
    url = str(item.get("url") or "")
    if url and not _is_allowed_domain(url, domains):
        return {}
    hostname = urlparse(url).hostname
    return {
        "title": str(item.get("title") or "")[:240],
        "url": url,
        "snippet": str(item.get("content") or item.get("snippet") or "")[:1000],
        "published_date": item.get("published_date"),
        "domain": hostname,
    }


def _search_evidence(
    topic: str,
    query: str,
    domains: tuple[str, ...],
    settings: SearchSettings,
    search_fn: SearchFn,
    symbol: str | None = None,
    symbol_index: int | None = None,
    symbol_total: int | None = None,
) -> dict[str, Any]:
    progress = (
        f" | 股票={symbol} | 进度={symbol_index}/{symbol_total}"
        if symbol and symbol_index and symbol_total
        else ""
    )
    logger.info("买入评估联网检索开始{} | 主题={} | 查询={}", progress, topic, query)
    attempts = max(1, int(settings.retry_attempts))
    retry_count = 0
    result: dict[str, Any] | None = None
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            result = search_fn(query, domains, settings.max_results)
            break
        except Exception as exc:
            last_error = exc
            retry_count = attempt
            if attempt >= attempts:
                break
            wait_seconds = max(0.0, float(settings.retry_wait_seconds))
            logger.warning(
                "买入评估联网检索失败{} | 主题={} | 第{}/{}次 | error={} | {}秒后重试",
                progress,
                topic,
                attempt,
                attempts,
                exc,
                wait_seconds,
            )
            if wait_seconds:
                time.sleep(wait_seconds)
    if result is None:
        logger.info(
            "买入评估联网检索完成失败{} | 主题={} | 总尝试次数={} | error={}",
            progress,
            topic,
            attempts,
            last_error,
        )
        return {
            "topic": topic,
            "query": query,
            "domains": list(domains),
            "results": [],
            "error": str(last_error) if last_error else "联网检索失败",
            "retry_count": retry_count,
        }
    logger.info(
        "买入评估联网检索完成{} | 主题={} | 结果数={} | 重试次数={}",
        progress,
        topic,
        len(result.get("results", [])),
        retry_count,
    )
    return {
        "topic": topic,
        "query": query,
        "domains": list(domains),
        "results": [item for item in result.get("results", []) if item],
        "retry_count": retry_count,
    }


def _stock_queries(symbol: str, evaluation_date: pd.Timestamp) -> dict[str, str]:
    code = symbol.split(".")[0]
    date_text = evaluation_date.strftime("%Y-%m-%d")
    prior_year = evaluation_date.year - 1
    return {
        "status": f'{code} {symbol} {date_text} 公司概况 股票简称 公司状态',
        "status_history": f'{code} {symbol} 撤销其他风险警示 撤销ST 退市风险警示 公告',
        "profile": f'{code} {symbol} 公司概况 所属行业 注册地 主营业务',
        "company_quality": f'{code} {symbol} 年度报告 公司治理 管理层 核心竞争力',
        "financials": f'{code} {prior_year}年度报告 主要会计数据 资产负债表 利润表 现金流量表',
        "valuation": f'{code} {symbol} 市盈率 市净率 估值',
        "shareholder_households": f'{code} {symbol} 股东户数 户均持股 筹码集中度 最近几期',
        "shareholder_top_ten": f'{code} {symbol} 十大股东 前十大流通股东 股东性质 变动 定期报告',
        "shareholder_northbound": f'{code} {symbol} 沪股通 深股通 香港中央结算 持股',
        "index": f'{code} {symbol} 成分股 样本股 指数 {date_text}',
        "risks": f'{code} {symbol} 重大事项 处罚 诉讼 风险提示',
    }


def _macro_queries(evaluation_date: pd.Timestamp, company_context: dict[str, Any]) -> dict[str, str]:
    date_text = evaluation_date.strftime("%Y-%m-%d")
    industry = str(company_context.get("industry") or "").strip()
    region = str(company_context.get("region") or "").strip()
    company_name = str(company_context.get("company_name") or "").strip()
    subject = " ".join(part for part in (industry, region, company_name) if part)
    return {
        "regional_economy": f"{date_text} {region} 经济运行 产业政策".strip(),
        "industry_policy": f"{date_text} {industry} 行业政策 产业政策".strip(),
        "macro_financing": f"{date_text} 货币政策 {subject} 行业影响".strip(),
        "capital_market": f"{date_text} 资本市场政策 {industry}".strip(),
    }


def _gather_macro_evidence(
    evaluation_date: pd.Timestamp,
    company_context: dict[str, Any],
    settings: SearchSettings,
    search_fn: SearchFn,
    symbol: str | None = None,
    symbol_index: int | None = None,
    symbol_total: int | None = None,
) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for topic, query in _macro_queries(evaluation_date, company_context).items():
        evidence.append(
            _search_evidence(
                f"宏观与政策环境-{topic}",
                query,
                AUTHORITATIVE_DOMAINS["macro_policy"],
                settings,
                search_fn,
                symbol,
                symbol_index,
                symbol_total,
            )
        )
    return evidence


def _gather_symbol_evidence(
    symbol: str,
    evaluation_date: pd.Timestamp,
    settings: SearchSettings,
    search_fn: SearchFn,
    symbol_index: int | None = None,
    symbol_total: int | None = None,
) -> dict[str, Any]:
    queries = _stock_queries(symbol, evaluation_date)
    logger.info(
        "买入评估步骤开始 | 股票={} | 进度={}/{} | 步骤=1/6 收集公司基础证据 | 检索主题数={}",
        symbol,
        symbol_index,
        symbol_total,
        len(queries),
    )
    return {
        topic: _search_evidence(
            topic,
            query,
            AUTHORITATIVE_DOMAINS[topic],
            settings,
            search_fn,
            symbol,
            symbol_index,
            symbol_total,
        )
        for topic, query in queries.items()
    }


def extract_company_context_with_llm(
    symbol: str,
    evaluation_date: pd.Timestamp,
    orders: pd.DataFrame,
    evidence: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    timeout: float,
) -> dict[str, Any]:
    """Extract date-aware company facts before tailoring macro searches."""
    if timeout <= 0:
        raise ValueError("llm timeout must be positive")
    logger.info("买入评估步骤开始 | 股票={} | 步骤=2/6 抽取公司上下文", symbol)
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
    facts = json.dumps(
        {
            "symbol": symbol,
            "evaluation_date": evaluation_date.strftime("%Y-%m-%d"),
            "orders": orders.to_dict(orient="records"),
            "status_evidence": [evidence.get("status"), evidence.get("status_history")],
            "profile_evidence": [evidence.get("profile"), evidence.get("industry")],
        },
        ensure_ascii=False,
        default=str,
    )
    system_prompt = (
        "你是A股公司资料抽取器。只使用提供的权威来源证据，不得使用记忆。"
        "必须按评估基准日判断状态：历史或未来才出现的 ST/退市信息不能用于当日；"
        "若披露显示撤销风险警示/摘牌复牌等且生效日期不晚于基准日，状态应为 normal。"
        "若权威证据明确显示基准日仍处于ST、*ST、退市、终止上市、退市整理或撤销上市，状态为 st/delisted。"
        "若无法确认，status_signal=uncertain，不要把关键词出现当作状态。"
        "industry、region、company_name 只能从证据中抽取；证据不足时返回空字符串。"
        '只输出JSON：{"company_name":"","industry":"","region":"","listed_exchange":"",'
        '"status_signal":"normal|st|delisted|uncertain","status_summary":"",'
        '"status_evidence":[{"title":"","url":"","summary":"","published_date":""}]}'
        "status_summary必须说明依据及其与评估基准日的关系。"
    )
    response = client.chat.completions.create(
        model=model,
        temperature=0.0,
        max_tokens=1600,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": facts},
        ],
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        timeout=timeout,
    )
    response_text = _response_content(response)
    logger.debug(
        "LLM响应接收 | 股票={} | 步骤=2/6 | 字符数={} | finish_reason={}",
        symbol,
        len(response_text),
        response.choices[0].finish_reason,
    )
    context = _normalize_company_context(
        symbol,
        _parse_json_response(response_text),
        _allowed_evidence_urls(evidence),
    )
    logger.info(
        "买入评估步骤完成 | 股票={} | 步骤=2/6 抽取公司上下文 | 状态={} | 行业={} | 地区={}",
        symbol,
        context.get("status_signal"),
        context.get("industry") or "未识别",
        context.get("region") or "未识别",
    )
    return context


def _fallback_company_context(symbol: str) -> dict[str, Any]:
    """Safe context used only for injected test evaluation functions."""
    return {
        "symbol": symbol,
        "company_name": "",
        "industry": "",
        "region": "",
        "listed_exchange": "",
        "status_signal": "uncertain",
        "status_summary": "未执行上下文抽取，状态待评估函数确认。",
        "status_evidence": [],
    }


def _normalize_company_context(
    symbol: str,
    raw: dict[str, Any],
    allowed_urls: set[str] | None = None,
) -> dict[str, Any]:
    status_signal = str(raw.get("status_signal") or "uncertain").lower()
    if status_signal not in {"normal", "st", "delisted", "uncertain"}:
        status_signal = "uncertain"
    return {
        "symbol": symbol,
        "company_name": str(raw.get("company_name") or "").strip(),
        "industry": str(raw.get("industry") or "").strip(),
        "region": str(raw.get("region") or "").strip(),
        "listed_exchange": str(raw.get("listed_exchange") or "").strip(),
        "status_signal": status_signal,
        "status_summary": str(raw.get("status_summary") or "").strip(),
        "status_evidence": _normalize_evidence(raw.get("status_evidence"), allowed_urls),
    }


def evaluate_symbol_with_llm(
    symbol: str,
    evaluation_date: pd.Timestamp,
    orders: pd.DataFrame,
    evidence: dict[str, Any],
    company_context: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    timeout: float,
) -> dict[str, Any]:
    """Ask the LLM for a strictly evidence-grounded structured assessment."""
    if timeout <= 0:
        raise ValueError("llm timeout must be positive")
    logger.info("买入评估步骤开始 | 股票={} | 步骤=4/6 七维基本面评估", symbol)
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
    facts = json.dumps(
        {
            "symbol": symbol,
            "evaluation_date": evaluation_date.strftime("%Y-%m-%d"),
            "same_day_orders": orders[["symbol", "price"]].to_dict(orient="records"),
            "company_context": company_context,
            "topic_evidence": evidence,
        },
        ensure_ascii=False,
        default=str,
    )
    system_prompt = (
        "你是严谨的A股买入信号基本面评估员。只使用用户提供的权威来源证据和已抽取的公司上下文，不得使用记忆补全事实。"
        "状态判定必须以评估基准日为准：历史 ST 名称、新闻标题或以后才生效的 ST/退市信息不能作为当日 ST 依据；"
        "若披露显示撤销风险警示且生效日期不晚于评估日，应视为非 ST。"
        "只有 company_context.status_signal 为 st 或 delisted 时才 eligible=false；uncertain 不等于 ST，但要降低置信度。"
        "所有评估必须限定在评估基准日；不能确认发布日期的证据只能保守使用。"
        "宏观与政策环境必须结合公司行业、地区和主营业务解释传导逻辑，不能写与该股票无关的泛宏观。"
        "每个维度输出0-10分、明确文字意见和证据；证据不足时写明证据不足并降低评分。"
        "股东分析必须评估最近几期股东户数、户均持股/筹码集中度趋势，以及十大股东/前十大流通股东进出；"
        "股东资金结构按以下类别归拢：" + "；".join(SHAREHOLDER_CATEGORIES) + "。"
        "股东名称只能依据官方披露判断或归为未识别，不得凭名称臆测资金性质。"
        "必须根据官方指数证据列出该股票在评估基准日的指数成分股归属；"
        "不要把指数样本调整、历史名单或非当日数据当作当日归属。"
        "只输出一个JSON对象，不要Markdown。字段："
        '{"eligible":true,"exclusion_reason":"","confidence":"high|medium|low",'
        '"status_assessment":"","index_memberships":[{"index_name":"","membership":"constituent|not_constituent|uncertain","summary":"","evidence":[]}],'
        '"aspects":[{"key":"macro_policy","score":0,"opinion":"","evidence":[]},'
        '{"key":"industry",...},{"key":"company_quality",...},{"key":"financials",...},'
        '{"key":"valuation",...},{"key":"shareholder_analysis",...},{"key":"risks",...}],"overall_score":0}'
        "其中evidence元素是{\"title\":\"\",\"url\":\"\",\"summary\":\"\",\"published_date\":\"\"}；"
        "summary用1-2句中文说明该证据如何支持本标的的该维度结论，禁止只给链接。"
        "若无法写出与标的相关的summary，就不要输出该证据。overall_score等于七个维度平均分。"
        "index_memberships只返回官方证据明确确认为成分股的具体指数；"
        "证据不足、历史样本、未来调整或非成分股都不要返回。"
    )
    response = client.chat.completions.create(
        model=model,
        temperature=0.0,
        max_tokens=5200,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": facts},
        ],
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        timeout=timeout,
    )
    assessment = normalize_llm_assessment(
        symbol,
        _parse_json_response(_response_content(response)),
        _allowed_evidence_urls(evidence),
    )
    logger.info(
        "买入评估步骤完成 | 股票={} | 步骤=4/6 七维基本面评估 | 综合评分={}",
        symbol,
        assessment.get("overall_score"),
    )
    return assessment


def _response_content(response: Any) -> str:
    """Extract parseable text from compatible ChatCompletion responses."""
    choice = response.choices[0]
    message = choice.message
    candidates: list[str] = []
    if message.content:
        candidates.append(str(message.content))
    for attribute in ("reasoning_content", "reasoning"):
        value = getattr(message, attribute, None)
        if value:
            candidates.append(str(value))
    if message.tool_calls:
        for tool_call in message.tool_calls:
            arguments = getattr(getattr(tool_call, "function", None), "arguments", None)
            if arguments:
                candidates.append(str(arguments))
    return "\n".join(candidates).strip()


def _parse_json_response(text: str) -> dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    if not text:
        raise ValueError("LLM returned empty content")
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"LLM response contains no JSON object: {text[:500]}") from None
        candidate = text[start : end + 1]
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise ValueError(f"LLM JSON parse failed: {exc}; response_preview={candidate[:500]}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("LLM assessment must be a JSON object")
    return parsed


def normalize_llm_assessment(
    symbol: str,
    raw: dict[str, Any],
    allowed_urls: set[str] | None = None,
) -> dict[str, Any]:
    """Normalize and clamp LLM output so report rendering remains stable."""
    if not raw.get("eligible"):
        return {
            "symbol": symbol,
            "eligible": False,
            "exclusion_reason": str(raw.get("exclusion_reason") or "权威证据不足以确认非ST/非退市状态"),
            "confidence": str(raw.get("confidence") or "low"),
            "index_memberships": _normalize_index_memberships(raw.get("index_memberships"), allowed_urls),
            "aspects": [],
            "overall_score": None,
        }
    raw_aspects = raw.get("aspects")
    raw_by_key: dict[str, dict[str, Any]] = {}
    if isinstance(raw_aspects, list):
        for item in raw_aspects:
            if isinstance(item, dict) and item.get("key") in ASPECT_LABELS:
                raw_by_key[str(item["key"])] = item
    elif isinstance(raw_aspects, dict):
        raw_by_key = {key: value for key, value in raw_aspects.items() if key in ASPECT_LABELS}

    aspects: list[dict[str, Any]] = []
    for key, label in ASPECTS:
        item = raw_by_key.get(key, {})
        aspects.append(
            {
                "key": key,
                "label": label,
                "score": _clamp_score(item.get("score")),
                "opinion": str(item.get("opinion") or "证据不足，无法形成可靠意见。"),
                "evidence": _normalize_evidence(item.get("evidence"), allowed_urls),
            }
        )
    overall = round(sum(float(item["score"]) for item in aspects) / len(aspects), 1)
    return {
        "symbol": symbol,
        "eligible": True,
        "exclusion_reason": "",
        "confidence": str(raw.get("confidence") or "low"),
        "status_assessment": str(raw.get("status_assessment") or "").strip(),
        "index_memberships": _normalize_index_memberships(raw.get("index_memberships"), allowed_urls),
        "aspects": aspects,
        "overall_score": _clamp_score(raw.get("overall_score", overall)) if raw.get("overall_score") is not None else overall,
    }


def _clamp_score(value: Any) -> float:
    try:
        return round(max(0.0, min(10.0, float(value))), 1)
    except (TypeError, ValueError):
        return 0.0


def _allowed_evidence_urls(
    symbol_evidence: dict[str, Any],
) -> set[str]:
    groups: list[dict[str, Any]] = []
    for value in symbol_evidence.values():
        groups.append(value)
        groups.extend(value.get("groups", []))
    return {
        str(item.get("url"))
        for group in groups
        for item in group.get("results", [])
        if item.get("url")
    }


def _normalize_evidence(value: Any, allowed_urls: set[str] | None = None) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    evidence: list[dict[str, str]] = []
    for item in value:
        if isinstance(item, dict) and item.get("url"):
            if allowed_urls is not None and str(item["url"]) not in allowed_urls:
                continue
            evidence.append(
                {
                    "title": str(item.get("title") or item["url"]),
                    "url": str(item["url"]),
                    "summary": str(item.get("summary") or "").strip()[:500],
                    "published_date": str(item.get("published_date") or "").strip(),
                }
            )
        elif isinstance(item, str):
            if allowed_urls is not None and item not in allowed_urls:
                continue
            evidence.append({"title": item, "url": item})
    return evidence[:5]


def _normalize_index_memberships(
    value: Any,
    allowed_urls: set[str] | None = None,
) -> list[dict[str, Any]]:
    memberships: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        membership = str(item.get("membership") or "uncertain").lower()
        index_name = str(item.get("index_name") or "").strip()
        evidence = _normalize_evidence(item.get("evidence"), allowed_urls)
        if membership != "constituent" or not index_name or not evidence:
            continue
        memberships.append(
            {
                "index_name": index_name,
                "membership": membership,
                "summary": str(item.get("summary") or "").strip()[:500],
                "evidence": evidence,
            }
        )
    return memberships[:10]


def evaluate_daily_buys(
    orders: pd.DataFrame,
    evaluation_date: pd.Timestamp,
    search_settings: SearchSettings,
    llm_settings: dict[str, Any],
    search_fn: SearchFn | None = None,
    context_fn: ContextFn | None = None,
    evaluation_fn: EvaluationFn | None = None,
    on_operation_completed: OperationCallback | None = None,
) -> dict[str, Any]:
    """Evaluate same-day buy operations only and return a structured payload."""
    daily_orders = select_daily_buys(orders, evaluation_date)
    logger.info(
        "买入评估准备完成 | 评估日期={} | 当日买入操作数={} | 待评估股票数={}",
        evaluation_date.strftime("%Y-%m-%d"),
        len(daily_orders),
        daily_orders["symbol"].nunique() if not daily_orders.empty else 0,
    )
    if search_fn is None:
        search_fn = lambda query, domains, max_results: default_search(
            search_settings, query, domains
        )
    if daily_orders.empty:
        return _payload(evaluation_date, daily_orders, {}, daily_orders)

    assessments: dict[str, dict[str, Any]] = {}
    symbols = daily_orders["symbol"].drop_duplicates().tolist()
    symbol_total = len(symbols)
    for symbol_index, symbol in enumerate(symbols, start=1):
        logger.info(
            "买入评估进度 | 股票={} | 第{}/{}只 | 步骤=开始",
            symbol,
            symbol_index,
            symbol_total,
        )
        symbol_orders = daily_orders[daily_orders["symbol"] == symbol]
        evidence = _gather_symbol_evidence(
            symbol,
            evaluation_date,
            search_settings,
            search_fn,
            symbol_index,
            symbol_total,
        )
        logger.info("买入评估步骤完成 | 股票={} | 第{}/{}只 | 步骤=1/6 收集公司基础证据", symbol, symbol_index, symbol_total)
        try:
            if context_fn is not None:
                logger.info("买入评估步骤开始 | 股票={} | 第{}/{}只 | 步骤=2/6 抽取公司上下文", symbol, symbol_index, symbol_total)
                company_context = context_fn(symbol, evaluation_date, symbol_orders, evidence)
                company_context = _normalize_company_context(
                    symbol,
                    company_context,
                    _allowed_evidence_urls(evidence),
                )
            elif evaluation_fn is not None:
                logger.info("买入评估步骤开始 | 股票={} | 第{}/{}只 | 步骤=2/6 使用注入上下文", symbol, symbol_index, symbol_total)
                company_context = _fallback_company_context(symbol)
            else:
                company_context = extract_company_context_with_llm(
                    symbol,
                    evaluation_date,
                    symbol_orders,
                    evidence,
                    base_url=str(llm_settings["base_url"]),
                    api_key=str(llm_settings["api_key"]),
                    model=str(llm_settings["model"]),
                    timeout=float(llm_settings["timeout"]),
                )
        except Exception as exc:
            logger.exception(
                "买入评估公司上下文抽取失败 | 股票={} | 第{}/{}只 | 已降级为证据不足并继续",
                symbol,
                symbol_index,
                symbol_total,
            )
            company_context = _fallback_company_context(symbol)
            company_context["status_summary"] = f"公司上下文抽取失败，已按证据不足处理：{exc}"
        logger.info(
            "买入评估步骤完成 | 股票={} | 第{}/{}只 | 步骤=2/6 抽取公司上下文 | 状态={}",
            symbol,
            symbol_index,
            symbol_total,
            company_context.get("status_signal"),
        )
        logger.info(
            "买入评估步骤开始 | 股票={} | 第{}/{}只 | 步骤=3/6 生成定向宏观与政策检索",
            symbol,
            symbol_index,
            symbol_total,
        )
        evidence["macro_policy"] = {
            "topic": "宏观与政策环境-定向检索",
            "company_context": company_context,
            "queries": list(_macro_queries(evaluation_date, company_context).values()),
            "groups": _gather_macro_evidence(
                evaluation_date,
                company_context,
                search_settings,
                search_fn,
                symbol,
                symbol_index,
                symbol_total,
            ),
        }
        evidence["macro_policy"]["results"] = [
            item
            for group in evidence["macro_policy"]["groups"]
            for item in group.get("results", [])
        ]
        logger.info(
            "买入评估步骤完成 | 股票={} | 第{}/{}只 | 步骤=3/6 生成定向宏观与政策检索 | 检索组数={}",
            symbol,
            symbol_index,
            symbol_total,
            len(evidence["macro_policy"]["groups"]),
        )
        logger.info("买入评估步骤开始 | 股票={} | 第{}/{}只 | 步骤=4/6 七维基本面评估", symbol, symbol_index, symbol_total)
        try:
            if evaluation_fn is None:
                assessment = evaluate_symbol_with_llm(
                    symbol,
                    evaluation_date,
                    symbol_orders,
                    evidence,
                    company_context,
                    base_url=str(llm_settings["base_url"]),
                    api_key=str(llm_settings["api_key"]),
                    model=str(llm_settings["model"]),
                    timeout=float(llm_settings["timeout"]),
                )
            else:
                assessment = normalize_llm_assessment(
                    symbol,
                    evaluation_fn(symbol, evaluation_date, symbol_orders, evidence),
                    _allowed_evidence_urls(evidence),
                )
        except Exception as exc:
            logger.exception("买入评估失败 | 股票={} | 第{}/{}只 | 步骤=4/6 七维基本面评估", symbol, symbol_index, symbol_total)
            assessment = {
                "symbol": symbol,
                "eligible": False,
                "exclusion_reason": f"评估失败：{exc}",
                "confidence": "low",
                "aspects": [],
                "overall_score": None,
            }
        logger.info(
            "买入评估步骤完成 | 股票={} | 第{}/{}只 | 步骤=5/6 校验证据链接与规范化结果",
            symbol,
            symbol_index,
            symbol_total,
        )
        if company_context.get("status_signal") in {"st", "delisted"}:
            logger.info(
                "买入评估状态阻断 | 股票={} | 第{}/{}只 | 状态={}",
                symbol,
                symbol_index,
                symbol_total,
                company_context.get("status_signal"),
            )
            assessment = {
                "symbol": symbol,
                "eligible": False,
                "exclusion_reason": (
                    company_context.get("status_summary")
                    or "评估基准日权威证据确认存在ST/退市状态。"
                ),
                "confidence": "high",
                "status_assessment": company_context.get("status_summary", ""),
                "index_memberships": assessment.get("index_memberships") or [],
                "aspects": [],
                "overall_score": None,
            }
        assessment["company_context"] = company_context
        logger.info(
            "买入评估步骤完成 | 股票={} | 第{}/{}只 | 步骤=6/6 汇总评估结果 | 结论={} | 综合评分={}",
            symbol,
            symbol_index,
            symbol_total,
            "可评估" if assessment.get("eligible") else "不评估",
            assessment.get("overall_score"),
        )
        assessments[symbol] = assessment
        if on_operation_completed is not None:
            for row in symbol_orders.sort_values(["timestamp"], kind="stable").to_dict(orient="records"):
                on_operation_completed(
                    {
                        "symbol": symbol,
                        "price": float(row["price"]),
                        "assessment": assessment,
                    }
                )
    logger.info("买入评估全部股票处理完成 | 待评估股票数={}", symbol_total)
    return _payload(evaluation_date, daily_orders, assessments, daily_orders)


def _payload(
    evaluation_date: pd.Timestamp,
    daily_orders: pd.DataFrame,
    assessments: dict[str, dict[str, Any]],
    all_daily_orders: pd.DataFrame,
) -> dict[str, Any]:
    operations: list[dict[str, Any]] = []
    for row in all_daily_orders.sort_values(["symbol", "timestamp"], kind="stable").to_dict(orient="records"):
        symbol = str(row["symbol"])
        operations.append(
            {
                "symbol": symbol,
                "price": float(row["price"]),
                "assessment": assessments.get(symbol),
            }
        )
    return {
        "report_type": "daily_buy_signal_fundamental_review",
        "evaluation_date": evaluation_date.strftime("%Y-%m-%d"),
        "operation_count": len(operations),
        "eligible_count": sum(
            1 for item in operations if (item.get("assessment") or {}).get("eligible")
        ),
        "operations": operations,
        "notes": [
            "仅评估评估基准日的买入操作；历史买入订单未参与。",
            "报告只展示股票代码和成交价格，不展示具体交易操作字段。",
            "指数归属仅依据官方指数来源；只展示官方证据确认的成分股指数，其余情况不展示。",
            "ST、*ST、退市、终止上市、退市整理和撤销上市标的不做评分。",
            "公司状态按评估基准日核实；历史 ST 名称或未来生效的风险警示不作为当日状态依据。",
            "宏观检索基于公司行业与地区定向生成；证据摘要必须说明与该标的的关系。",
        ],
    }


class IncrementalBuyEvaluationMarkdownWriter:
    """Append one Markdown section as each same-day buy is completed."""
    def __init__(self, output_path: Path, evaluation_date: str, operation_count: int) -> None:
        self.output_path = Path(output_path)
        self.operation_count = int(operation_count)
        self.completed_count = 0
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(
            "\n".join(
                [
                    f"# 买入信号评估 {evaluation_date}",
                    "",
                    f"- 评估基准日：{evaluation_date}",
                    f"- 当日买入操作数：{operation_count}",
                    "- 说明：本报告为基本面信号复核，不构成投资建议。",
                    "- 输出模式：每完成一只股票立即追加该股票的评估内容。",
                    "",
                    "## 逐只评估",
                    "",
                ]
            ),
            encoding="utf-8",
        )

    def append_operation(self, operation: dict[str, Any]) -> None:
        """Append one completed operation and flush it to disk immediately."""
        self.completed_count += 1
        section = _render_operation_section(self.completed_count, operation)
        with self.output_path.open("a", encoding="utf-8") as handle:
            handle.write(section)
            handle.flush()
        logger.info(
            "买入评估增量输出完成 | 股票={} | 第{}/{}笔",
            operation.get("symbol"),
            self.completed_count,
            self.operation_count,
        )

    def finalize(self, payload: dict[str, Any]) -> None:
        """Append final summary and report rules once all operations finish."""
        lines = [
            "",
            "## 结果汇总",
            "",
            "| 序号 | 股票代码 | 成交价格 | 综合评分 | 结论 |",
            "|---:|---|---:|---:|---|",
        ]
        for index, operation in enumerate(payload.get("operations", []), start=1):
            assessment = operation.get("assessment") or {}
            if assessment.get("eligible"):
                conclusion = f"可评估（{assessment.get('confidence', 'low')}置信度）"
                overall = assessment.get("overall_score")
            else:
                conclusion = "不评估"
                overall = "-"
            lines.append(
                f"| {index} | {_md(operation.get('symbol'))} | {operation.get('price', 0):g} | "
                f"{overall} | {_md(conclusion)} |"
            )
        lines.extend(["", "## 评估规则", ""])
        lines.extend(f"- {note}" for note in payload.get("notes", []))
        with self.output_path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines).rstrip() + "\n")
            handle.flush()


def render_buy_evaluation_markdown(payload: dict[str, Any]) -> str:
    """Render the structured review as a human-readable Chinese Markdown report."""
    lines = [
        f"# 买入信号评估 {payload['evaluation_date']}",
        "",
        f"- 评估基准日：{payload['evaluation_date']}",
        f"- 当日买入操作数：{payload['operation_count']}",
        f"- 可评估标的：{payload['eligible_count']}",
        "- 说明：本报告为基本面信号复核，不构成投资建议。",
        "",
        "## 结果汇总",
        "",
        "| 序号 | 股票代码 | 成交价格 | 综合评分 | 结论 |",
        "|---:|---|---:|---:|---|",
    ]
    for index, operation in enumerate(payload["operations"], start=1):
        assessment = operation.get("assessment") or {}
        if assessment.get("eligible"):
            conclusion = f"可评估（{assessment.get('confidence', 'low')}置信度）"
            overall = assessment.get("overall_score")
        else:
            conclusion = "不评估"
            overall = "-"
        lines.append(
            f"| {index} | {_md(operation['symbol'])} | {operation['price']:g} | "
            f"{overall} | {_md(conclusion)} |"
        )

    lines.extend(["", "## 逐操作评估", ""])
    for index, operation in enumerate(payload["operations"], start=1):
        lines.extend(_render_operation_section(index, operation).rstrip("\n").splitlines())

    lines.extend(["## 评估规则", ""])
    lines.extend(f"- {note}" for note in payload.get("notes", []))
    return "\n".join(lines).rstrip() + "\n"


def _md(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _render_operation_section(index: int, operation: dict[str, Any]) -> str:
    """Render one completed operation for both incremental and full reports."""
    assessment = operation.get("assessment") or {}
    lines = [
        f"### {index}. {operation.get('symbol')}",
        "",
        f"- 股票代码：{_md(operation.get('symbol'))}",
        f"- 成交价格：{operation.get('price', 0):g}",
    ]
    if not assessment.get("eligible"):
        lines.extend(
            [
                f"- 不评估原因：{_md(assessment.get('exclusion_reason') or '未生成评估')}",
                *_index_membership_lines(assessment),
                "",
            ]
        )
        return "\n".join(lines) + "\n"
    lines.extend(
        [
            f"- 综合评分：{assessment.get('overall_score')}/10",
            f"- 置信度：{_md(assessment.get('confidence', 'low'))}",
            f"- 公司：{_md((assessment.get('company_context') or {}).get('company_name', ''))}",
            f"- 行业/地区：{_md((assessment.get('company_context') or {}).get('industry', ''))} / {_md((assessment.get('company_context') or {}).get('region', ''))}",
            f"- 状态判定：{_md(assessment.get('status_assessment') or '见证据摘要')}",
            *_index_membership_lines(assessment),
            "",
            "| 评估维度 | 打分 | 文字意见 | 依据 |",
            "|---|---:|---|---|",
        ]
    )
    for aspect in assessment.get("aspects", []):
        evidence = "；".join(
            f"{_md(item.get('summary') or item.get('title') or '')}（[{_md(item.get('title') or '来源')}]({_md(item.get('url', ''))})）"
            for item in aspect.get("evidence", [])
        )
        lines.append(
            f"| {_md(aspect.get('label', aspect.get('key', '')))} | {aspect.get('score')} | "
            f"{_md(aspect.get('opinion', ''))} | {evidence or '-'} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def _index_membership_lines(assessment: dict[str, Any]) -> list[str]:
    memberships = assessment.get("index_memberships") or []
    if not memberships:
        return []
    lines = ["- 指数成分股："]
    for item in memberships:
        index_name = item.get("index_name")
        membership = "成分股"
        evidence = "；".join(
            f"{_md(source.get('summary') or source.get('title') or '')}（[{_md(source.get('title') or '来源')}]({_md(source.get('url', ''))})）"
            for source in item.get("evidence", [])
        )
        summary = _md(item.get("summary") or "")
        detail = "；".join(part for part in (summary, evidence) if part)
        lines.append(f"  - {_md(index_name)}：{membership}{(' — ' + detail) if detail else ''}")
    return lines


def default_search_settings(
    retry_attempts: int | None = None,
    retry_wait_seconds: float | None = None,
) -> SearchSettings:
    """Build search settings from environment variables."""
    return SearchSettings(
        provider=os.getenv("QRA_SEARCH_PROVIDER", "auto"),
        api_key=os.getenv("QRA_SEARCH_API_KEY") or os.getenv("TAVILY_API_KEY"),
        max_results=max(1, int(os.getenv("QRA_SEARCH_MAX_RESULTS", "4"))),
        retry_attempts=max(1, int(retry_attempts if retry_attempts is not None else os.getenv("QRA_SEARCH_RETRY_ATTEMPTS", "2"))),
        retry_wait_seconds=max(0.0, float(retry_wait_seconds if retry_wait_seconds is not None else os.getenv("QRA_SEARCH_RETRY_WAIT_SECONDS", "60"))),
    )


def evaluate_buys(
    orders_input: Path | pd.DataFrame,
    output_path: Path,
    evaluation_date: str | None,
    llm_settings: dict[str, Any],
    search_settings: SearchSettings | None = None,
) -> Path:
    """Load optional orders input, run the review and write Markdown or JSON output."""
    from .orders import load_orders

    orders = orders_input if isinstance(orders_input, pd.DataFrame) else load_orders(orders_input)
    date = resolve_evaluation_date(orders, evaluation_date)
    logger.info(
        "买入评估输入解析完成 | 订单总行数={} | 评估日期={}",
        len(orders),
        date.strftime("%Y-%m-%d"),
    )
    daily_orders = select_daily_buys(orders, date)
    incremental_writer = None
    if output_path.suffix.lower() != ".json":
        incremental_writer = IncrementalBuyEvaluationMarkdownWriter(
            output_path,
            date.strftime("%Y-%m-%d"),
            len(daily_orders),
        )
    payload = evaluate_daily_buys(
        orders,
        date,
        search_settings or default_search_settings(),
        llm_settings,
        on_operation_completed=incremental_writer.append_operation if incremental_writer else None,
    )
    if output_path.suffix.lower() == ".json":
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    else:
        incremental_writer.finalize(payload)
    return output_path
