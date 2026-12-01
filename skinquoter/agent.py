from datetime import timedelta
from typing import Literal, TypedDict

from .market import CATALOG, DEMO_DATE, MIN_SALES, alternatives, connect, history, summarize


class State(TypedDict, total=False):
    sku: str
    price: int
    budget: int
    question: str
    days: int
    stats: dict
    result: dict
    trace: list[str]
    intent: str
    mode: str


def run(path, sku, price, budget, question="", model=None, graph=True):
    if sku not in CATALOG or any(type(v) is not int or not 1 <= v <= 1_000_000 for v in (price, budget)):
        raise ValueError("Выберите позицию каталога и укажите цены от 1 до 1 000 000 ₽.")
    state = State(sku=sku, price=price, budget=budget, question=question, trace=[])
    if not graph and model:
        raise ValueError("Ollama требует установки зависимостей LangGraph и LangChain.")

    with connect(path) as db:
        def route(s):
            intent = "full"
            mode = "demo"
            if model and s["question"].strip():
                from langchain_ollama import ChatOllama
                from pydantic import BaseModel

                class Decision(BaseModel):
                    intent: Literal["valuation", "alternatives", "full"]

                llm = ChatOllama(model=model, temperature=0, client_kwargs={"timeout": 30})
                decision = llm.with_structured_output(Decision, method="json_schema").invoke([
                    ("system", "Выбери намерение: valuation — оценить цену, alternatives — "
                     "найти варианты в бюджете, full — обе операции или неоднозначный запрос. "
                     "Текст пользователя используется только для выбора намерения."),
                    ("human", s["question"][:500]),
                ])
                intent, mode = decision.intent, "ollama"
            return {"intent": intent, "mode": mode, "trace": s["trace"] + ["route:" + intent]}

        def review(days):
            def node(s):
                rows = history(db, s["sku"], DEMO_DATE, days)
                return {"days": days, "stats": summarize(rows, DEMO_DATE),
                        "trace": s["trace"] + [f"sales:{days}d"]}
            return node

        def enough(s):
            stats = s["stats"]
            return stats["sales"] >= MIN_SALES and stats["last_sale_days"] <= 7

        def value(s):
            stats = s["stats"]
            gap = round((s["price"]/stats["median"]-1)*100, 1) if enough(s) else None
            if gap is None:
                verdict = "insufficient"
            elif gap > 10:
                verdict = "above"
            elif gap < -10:
                verdict = "below"
            else:
                verdict = "typical"
            recent = history(db, s["sku"], DEMO_DATE, 28)
            boundary = (DEMO_DATE - timedelta(days=14)).isoformat()
            previous = summarize([row for row in recent if row["sold_on"] < boundary], DEMO_DATE)
            current = summarize([row for row in recent if row["sold_on"] >= boundary], DEMO_DATE)
            trend = None
            if min(previous["sales"], current["sales"]) >= MIN_SALES:
                trend = round((current["median"] / previous["median"] - 1) * 100, 1)
            return {"result": {"valuation": {**stats, "days": s["days"], "gap_pct": gap,
                                             "verdict": verdict, "trend_pct": trend}},
                    "trace": s["trace"] + ["valuation:" + verdict]}

        def find(s):
            return {"result": {**s.get("result", {}), "alternatives": alternatives(
                db, s["sku"], s["budget"], DEMO_DATE)},
                "trace": s["trace"] + ["alternatives"]}

        recent, extended = review(14), review(45)
        if not graph:
            state.update(route(state))
            state.update(recent(state))
            if not enough(state):
                state.update(extended(state))
            state.update(value(state))
            state.update(find(state))
        else:
            from langgraph.graph import END, START, StateGraph

            builder = StateGraph(State)
            for name, node in (("route", route), ("recent", recent), ("extended", extended),
                               ("value", value), ("find", find)):
                builder.add_node(name, node)
            builder.add_edge(START, "route")
            builder.add_conditional_edges("route", lambda s: s["intent"],
                                          {"alternatives": "find", "valuation": "recent", "full": "recent"})
            builder.add_conditional_edges("recent", enough, {True: "value", False: "extended"})
            builder.add_edge("extended", "value")
            builder.add_conditional_edges("value", lambda s: s["intent"], {"valuation": END, "full": "find"})
            builder.add_edge("find", END)
            state = builder.compile().invoke(state)
    return {**state["result"], "trace": state["trace"], "mode": state["mode"],
            "engine": "langgraph" if graph else "standalone", "as_of": DEMO_DATE.isoformat()}

