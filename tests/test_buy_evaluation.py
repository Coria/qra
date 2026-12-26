from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from qra_agent.buy_evaluation import (
    IncrementalBuyEvaluationMarkdownWriter,
    SearchSettings,
    _parse_json_response,
    evaluate_daily_buys,
    render_buy_evaluation_markdown,
    resolve_evaluation_date,
    select_daily_buys,
)


def _orders() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-04",
                    "2024-01-04",
                ]
            ),
            "symbol": ["000001.SZ", "600000.SH", "000001.SZ", "600000.SH"],
            "size": [100.0, 200.0, 300.0, 400.0],
            "price": [10.0, 11.0, 12.0, 13.0],
            "side": ["Buy", "Buy", "Sell", "Buy"],
            "fees": [1.0, 1.0, 1.0, 1.0],
        }
    )


def _eligible_assessment() -> dict:
    return {
        "eligible": True,
        "confidence": "medium",
        "index_memberships": [
            {
                "index_name": "沪深300",
                "membership": "constituent",
                "summary": "官方成分股名单包含该股票。",
                "evidence": [{"title": "官方披露", "url": "https://www.cninfo.com.cn/disclosure"}],
            }
        ],
        "aspects": [
            {"key": "macro_policy", "score": 7, "opinion": "政策中性偏积极", "evidence": []},
            {"key": "industry", "score": 6, "opinion": "景气度一般", "evidence": []},
            {
                "key": "company_quality",
                "score": 8,
                "opinion": "质地较好",
                "evidence": [
                    {"title": "不可信链接", "url": "https://blog.example.com/company"},
                    {"title": "官方披露", "url": "https://www.cninfo.com.cn/disclosure"},
                ],
            },
            {"key": "financials", "score": 7, "opinion": "报表稳健", "evidence": []},
            {"key": "valuation", "score": 6, "opinion": "估值中性", "evidence": []},
            {"key": "shareholder_analysis", "score": 7, "opinion": "筹码趋势稳定", "evidence": []},
            {"key": "risks", "score": 8, "opinion": "风险可控", "evidence": []},
        ],
    }


class TestDailyBuyEvaluation(unittest.TestCase):
    def test_resolve_and_select_only_same_day_buys(self) -> None:
        orders = _orders()
        date = resolve_evaluation_date(orders)
        self.assertEqual(date.strftime("%Y-%m-%d"), "2024-01-04")
        selected = select_daily_buys(orders, date)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected["side"].unique().tolist(), ["Buy"])
        self.assertEqual(selected.iloc[0]["symbol"], "600000.SH")

    def test_evaluate_daily_buys_preserves_operations_and_exclusions(self) -> None:
        orders = _orders()
        date = resolve_evaluation_date(orders)
        searches: list[str] = []

        def search_fn(query: str, domains: tuple[str, ...], max_results: int) -> dict:
            searches.append(query)
            self.assertTrue(domains)
            self.assertGreater(max_results, 0)
            return {
                "results": [
                    {"title": "官方披露", "url": "https://www.cninfo.com.cn/disclosure", "content": "披露摘要"}
                ]
            }

        def evaluation_fn(symbol: str, evaluation_date: pd.Timestamp, orders: pd.DataFrame, evidence: dict) -> dict:
            if symbol == "000001.SZ":
                return {"eligible": False, "exclusion_reason": "权威披露显示ST", "confidence": "high"}
            return _eligible_assessment()

        payload = evaluate_daily_buys(
            orders,
            date,
            SearchSettings("duckduckgo", None, 4),
            {},
            search_fn=search_fn,
            evaluation_fn=evaluation_fn,
        )

        self.assertEqual(payload["operation_count"], 1)
        self.assertEqual(payload["eligible_count"], 1)
        operation = payload["operations"][0]
        self.assertEqual(operation["symbol"], "600000.SH")
        self.assertEqual(set(operation), {"symbol", "price", "assessment"})
        self.assertEqual(operation["assessment"]["overall_score"], 7.0)
        self.assertEqual(operation["assessment"]["aspects"][0]["label"], "宏观与政策环境")
        self.assertEqual(operation["assessment"]["aspects"][-2]["label"], "股东分析")
        self.assertEqual(len(operation["assessment"]["aspects"]), 7)
        self.assertEqual(operation["assessment"]["index_memberships"][0]["index_name"], "沪深300")
        evidence = operation["assessment"]["aspects"][2]["evidence"]
        self.assertEqual(evidence[0]["url"], "https://www.cninfo.com.cn/disclosure")
        self.assertTrue(searches)
        self.assertTrue(any("股东户数" in query for query in searches))
        self.assertTrue(any("十大股东" in query for query in searches))
        self.assertTrue(any("香港中央结算" in query for query in searches))

    def test_company_context_tailors_macro_search_and_evidence_summary(self) -> None:
        orders = _orders()
        date = resolve_evaluation_date(orders)
        searches: list[str] = []

        def search_fn(query: str, domains: tuple[str, ...], max_results: int) -> dict:
            searches.append(query)
            return {
                "results": [
                    {
                        "title": "行业政策",
                        "url": "https://www.miit.gov.cn/policy",
                        "content": "半导体产业政策支持研发和设备更新",
                        "published_date": "2024-01-04",
                    }
                ]
            }

        def context_fn(symbol: str, evaluation_date: pd.Timestamp, orders: pd.DataFrame, evidence: dict) -> dict:
            return {
                "company_name": "测试半导体公司",
                "industry": "半导体",
                "region": "江苏",
                "status_signal": "normal",
                "status_summary": "2024-01-04官方概况未显示风险警示。",
            }

        def evaluation_fn(symbol: str, evaluation_date: pd.Timestamp, orders: pd.DataFrame, evidence: dict) -> dict:
            self.assertIn("半导体", evidence["macro_policy"]["queries"][1])
            assessment = _eligible_assessment()
            assessment["status_assessment"] = "非ST"
            assessment["aspects"][0]["evidence"] = [
                {
                    "title": "行业政策",
                    "url": "https://www.miit.gov.cn/policy",
                    "summary": "政策支持半导体研发，与公司主业直接相关。",
                }
            ]
            return assessment

        payload = evaluate_daily_buys(
            orders,
            date,
            SearchSettings("duckduckgo", None, 4),
            {},
            search_fn=search_fn,
            context_fn=context_fn,
            evaluation_fn=evaluation_fn,
        )

        self.assertTrue(any("半导体" in query or "江苏" in query for query in searches))
        assessment = payload["operations"][0]["assessment"]
        self.assertEqual(assessment["company_context"]["industry"], "半导体")
        self.assertEqual(assessment["company_context"]["status_signal"], "normal")
        self.assertEqual(assessment["aspects"][0]["evidence"][0]["summary"], "政策支持半导体研发，与公司主业直接相关。")
        self.assertIn("与公司主业直接相关", render_buy_evaluation_markdown(payload))

    def test_date_aware_status_signal_blocks_evaluation(self) -> None:
        def context_fn(symbol: str, evaluation_date: pd.Timestamp, orders: pd.DataFrame, evidence: dict) -> dict:
            return {
                "status_signal": "st",
                "status_summary": "基准日官方状态为其他风险警示。",
            }

        payload = evaluate_daily_buys(
            _orders(),
            pd.Timestamp("2024-01-04"),
            SearchSettings("duckduckgo", None, 4),
            {},
            search_fn=lambda query, domains, max_results: {"results": []},
            context_fn=context_fn,
            evaluation_fn=lambda symbol, date, orders, evidence: _eligible_assessment(),
        )
        self.assertFalse(payload["operations"][0]["assessment"]["eligible"])

    def test_only_confirmed_index_memberships_are_listed(self) -> None:
        def evaluation_fn(symbol: str, evaluation_date: pd.Timestamp, orders: pd.DataFrame, evidence: dict) -> dict:
            assessment = _eligible_assessment()
            assessment["index_memberships"] = [
                {
                    "index_name": "沪深300",
                    "membership": "constituent",
                    "summary": "官方成分股名单包含该股票。",
                    "evidence": [{"title": "官方披露", "url": "https://www.cninfo.com.cn/disclosure"}],
                },
                {"index_name": "中证500", "membership": "uncertain", "summary": "证据不足。"},
                {"index_name": "创业板指", "membership": "not_constituent", "summary": "官方名单未包含。"},
                {"index_name": "未证实指数", "membership": "constituent", "summary": "没有证据。"},
            ]
            return assessment

        payload = evaluate_daily_buys(
            _orders(),
            pd.Timestamp("2024-01-04"),
            SearchSettings("duckduckgo", None, 4),
            {},
            search_fn=lambda query, domains, max_results: {
                "results": [{"title": "官方披露", "url": "https://www.cninfo.com.cn/disclosure"}]
            },
            evaluation_fn=evaluation_fn,
        )
        memberships = payload["operations"][0]["assessment"]["index_memberships"]
        self.assertEqual([item["index_name"] for item in memberships], ["沪深300"])
        markdown = render_buy_evaluation_markdown(payload)
        self.assertIn("沪深300：成分股", markdown)
        self.assertNotIn("中证500", markdown)
        self.assertNotIn("证据不足", markdown)

    def test_failed_search_waits_and_retries_once(self) -> None:
        search_call_count = 0

        def search_fn(query: str, domains: tuple[str, ...], max_results: int) -> dict:
            nonlocal search_call_count
            search_call_count += 1
            if search_call_count == 1:
                raise RuntimeError("network temporarily unavailable")
            return {
                "results": [
                    {"title": "官方披露", "url": "https://www.cninfo.com.cn/disclosure", "content": "披露摘要"}
                ]
            }

        def evaluation_fn(symbol: str, evaluation_date: pd.Timestamp, orders: pd.DataFrame, evidence: dict) -> dict:
            return _eligible_assessment()

        with patch("qra_agent.buy_evaluation.time.sleep") as sleep:
            payload = evaluate_daily_buys(
                _orders(),
                pd.Timestamp("2024-01-04"),
                SearchSettings(
                    "duckduckgo",
                    None,
                    4,
                    retry_attempts=2,
                    retry_wait_seconds=60.0,
                ),
                {},
                search_fn=search_fn,
                evaluation_fn=evaluation_fn,
            )

        sleep.assert_called_once_with(60.0)
        self.assertGreaterEqual(search_call_count, 2)
        self.assertGreaterEqual(payload["operations"][0]["assessment"]["overall_score"], 0)

    def test_markdown_report_renders_scores_and_exclusion(self) -> None:
        payload = evaluate_daily_buys(
            _orders(),
            pd.Timestamp("2024-01-04"),
            SearchSettings("duckduckgo", None, 4),
            {},
            search_fn=lambda query, domains, max_results: {
                "results": [{"title": "官方披露", "url": "https://www.cninfo.com.cn/disclosure"}]
            },
            evaluation_fn=lambda symbol, date, orders, evidence: _eligible_assessment(),
        )
        markdown = render_buy_evaluation_markdown(payload)
        self.assertIn("# 买入信号评估 2024-01-04", markdown)
        self.assertIn("宏观与政策环境", markdown)
        self.assertIn("综合评分", markdown)
        self.assertIn("指数成分股", markdown)
        self.assertIn("沪深300：成分股", markdown)
        self.assertNotIn("订单ID", markdown)
        self.assertNotIn("成交额", markdown)
        self.assertNotIn("买入数量", markdown)

    def test_incremental_writer_appends_each_operation(self) -> None:
        completed: list[dict] = []
        with TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "buy_report.md"
            writer = IncrementalBuyEvaluationMarkdownWriter(output_path, "2024-01-04", 1)

            def on_operation_completed(operation: dict) -> None:
                completed.append(operation)
                writer.append_operation(operation)

            payload = evaluate_daily_buys(
                _orders(),
                pd.Timestamp("2024-01-04"),
                SearchSettings("duckduckgo", None, 4),
                {},
                search_fn=lambda query, domains, max_results: {
                    "results": [{"title": "官方披露", "url": "https://www.cninfo.com.cn/disclosure"}]
                },
                evaluation_fn=lambda symbol, date, orders, evidence: _eligible_assessment(),
                on_operation_completed=on_operation_completed,
            )
            writer.finalize(payload)
            markdown = output_path.read_text(encoding="utf-8")

        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0]["symbol"], "600000.SH")
        self.assertIn("每完成一只股票立即追加", markdown)
        self.assertIn("### 1. 600000.SH", markdown)
        self.assertIn("综合评分：7.0/10", markdown)
        self.assertIn("## 结果汇总", markdown)

    def test_context_extraction_failure_does_not_stop_evaluation(self) -> None:
        def context_fn(symbol: str, evaluation_date: pd.Timestamp, orders: pd.DataFrame, evidence: dict) -> dict:
            raise RuntimeError("LLM returned empty content")

        payload = evaluate_daily_buys(
            _orders(),
            pd.Timestamp("2024-01-04"),
            SearchSettings("duckduckgo", None, 4),
            {},
            search_fn=lambda query, domains, max_results: {"results": []},
            context_fn=context_fn,
            evaluation_fn=lambda symbol, date, orders, evidence: _eligible_assessment(),
        )
        assessment = payload["operations"][0]["assessment"]
        self.assertTrue(assessment["eligible"])
        self.assertEqual(assessment["company_context"]["status_signal"], "uncertain")
        self.assertIn("公司上下文抽取失败", assessment["company_context"]["status_summary"])

    def test_parse_json_response_ignores_thinking_section(self) -> None:
        text = '<think>这里不是结果。</think>```json\n{"eligible": true}\n```'
        self.assertEqual(_parse_json_response(text), {"eligible": True})

    def test_parse_json_response_rejects_empty_content(self) -> None:
        with self.assertRaisesRegex(ValueError, "LLM returned empty content"):
            _parse_json_response("")


if __name__ == "__main__":
    unittest.main()
