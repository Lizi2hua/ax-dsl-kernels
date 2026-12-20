#!/usr/bin/env python3
"""1/2/4/8-user concurrent throughput benchmark for Qwen3.8-Flash-Next on A256S Kit."""
import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request

PEAK_PROMPTS = [
    "Derive the Maclaurin series of sin(x), cos(x), and e^x up to the x^7 term, showing each derivative cleanly.",
    "Write a complete Python implementation of Dijkstra's shortest path algorithm using heapq, plus a small test graph.",
    "Write a clean C++17 LRU cache class supporting O(1) get and put using std::list and std::unordered_map.",
    "Write a standalone HTML+SVG animated pelican riding a bicycle across a sunlit road with rotating wheels.",
    "Write a Python implementation of merge sort and quick sort side by side, with time complexity analysis.",
    "Write a clean SQL schema and queries for an e-commerce order system with users, products, orders, and order_items.",
    "Write a complete Python implementation of a Trie (prefix tree) supporting insert, search, starts_with, and delete.",
    "Derive the closed-form solution for the quadratic equation ax^2 + bx + c = 0 by completing the square, with two numerical examples.",
]

MIXED_PROMPTS = [
    "Write a complete Python implementation of Dijkstra's shortest path algorithm using heapq with comments.",
    "请详细介绍一下深圳市的地理特点、气候特征以及主要科技产业发展历程。",
    "Explain how TCP three-way handshake, congestion control (CUBIC), and flow control work in detail.",
    "Derive the Maclaurin series of ln(1+x) and arctan(x) up to degree 7 and discuss their radii of convergence.",
    "请用通俗易懂的语言解释量子纠缠、量子叠加与经典概率分布之间的本质区别。",
    "Write a C++ thread-safe bounded ring buffer using std::mutex and std::condition_variable.",
    "Compare B-Tree, B+Tree, and LSM-Tree storage engines in terms of read, write, and space amplification.",
    "请列举中国唐代最具代表性的五位诗人，并分别介绍他们的诗歌风格和代表作品。",
]

CN_CHAT_PROMPTS = [
    "周末想带家人去深圳周边两日自驾游，有两个小学生和一个老人，请规划一份节奏轻松、兼顾美食与自然风光的详细行程。",
    "如果你是一只生活在明朝江南小镇的橘猫，请用第一人称写一篇生动有趣的散文，描述你从清晨到深夜的一天见闻。",
    "一个刚工作两年的软件工程师，正在纠结继续深耕底层系统开发还是转向大模型应用架构，请从多个维度给出务实分析。",
    "为什么很多人在深夜更容易产生强烈的创作欲望或情绪波动？请从生理节律、心理学和社会环境三个角度深入探讨。",
    "请构思一个发生在新海诚风格雨季东京的短篇科幻故事大纲，包含人物设定、核心悬念和温暖治愈的结局。",
    "如何在预算有限的情况下，把一间 20 平方米的出租屋改造成兼顾居家办公、阅读和做饭的舒适小空间？请给具体方案。",
    "分析一下近十年国产新能源汽车在电池技术、智能座舱和供应链整合方面的核心突破，以及未来五年的主要挑战。",
    "写一封给十年前自己的长信，谈谈这些年对友情、健康、时间复利和保持好奇心的切身体会，语气真诚克制。",
]

SUITES = {
    "peak": PEAK_PROMPTS,
    "mixed": MIXED_PROMPTS,
    "cn_chat": CN_CHAT_PROMPTS,
}


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post_chat(base_url, prompt, max_tokens=256, temperature=0.0):
    payload = {
        "model": "qwen3.8-flash-next",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with _OPENER.open(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    tim = data.get("timings", {})
    usg = data.get("usage", {})
    return {
        "wall_s": dt,
        "prompt_n": usg.get("prompt_tokens", tim.get("prompt_n", 0)),
        "gen_n": usg.get("completion_tokens", tim.get("predicted_n", 0)),
        "pp_ms": tim.get("prompt_ms", 0.0),
        "eval_ms": tim.get("predicted_ms", 0.0),
        "tg_tps": tim.get("predicted_per_second", 0.0),
    }


def run_bench(base_url, suite_name, n_users, max_tokens, temp):
    prompts = SUITES[suite_name][:n_users]
    t0 = time.perf_counter()
    res = [None] * n_users
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_users) as ex:
        futs = {ex.submit(post_chat, base_url, p, max_tokens, temp): i for i, p in enumerate(prompts)}
        for fut in concurrent.futures.as_completed(futs):
            res[futs[fut]] = fut.result()
    wall = time.perf_counter() - t0
    tot_gen = sum(r["gen_n"] for r in res)
    tgs = [r["tg_tps"] for r in res]
    eval_ms_max = max(r["eval_ms"] for r in res)
    agg_wall = tot_gen / wall if wall > 0 else 0.0
    agg_eval = tot_gen / (eval_ms_max / 1000.0) if eval_ms_max > 0 else 0.0
    mean_user = sum(tgs) / len(tgs)
    print(
        f"BENCH suite={suite_name:7s} np={n_users} max_tok={max_tokens} temp={temp:.1f} | "
        f"tot_gen={tot_gen:4d} wall={wall:5.2f}s | agg_wall={agg_wall:6.2f} t/s agg_eval={agg_eval:6.2f} t/s | "
        f"per_user_mean={mean_user:6.2f} t/s (min={min(tgs):5.2f}, max={max(tgs):5.2f})"
    )
    return {
        "suite": suite_name,
        "np": n_users,
        "tot_gen": tot_gen,
        "wall_s": round(wall, 3),
        "agg_wall_tps": round(agg_wall, 2),
        "agg_eval_tps": round(agg_eval, 2),
        "per_user_mean_tps": round(mean_user, 2),
        "per_user_min_tps": round(min(tgs), 2),
        "per_user_max_tps": round(max(tgs), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--suite", required=True, choices=["peak", "mixed", "cn_chat", "all"])
    ap.add_argument("--np", type=int, required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.0)
    args = ap.parse_args()

    suites = ["peak", "mixed", "cn_chat"] if args.suite == "all" else [args.suite]
    for s in suites:
        run_bench(args.url, s, args.np, args.max_tokens, args.temp)


if __name__ == "__main__":
    main()
