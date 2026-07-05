#!/usr/bin/env python3
"""DSpark serve へのターミナル対話クライアント (tok/s + accept_len 実測表示付き)。

各ターンの後に実測統計を出す:
  gen tok/s  = completion_tokens / 生成時間 (first token 以降、prefill 除外)
  TTFT       = リクエスト送信から最初のトークンまで
  accept_len = /metrics の spec-decode カウンタ差分から算出 (draft 当たり率)

コマンド: /temp 0.7 | /sys <プロンプト> | /reset | /quit
既定 temperature=1.0 (sampling = DSpark の勝ち regime)。/temp 0 で greedy 最高速。
"""
import json, sys, time, urllib.request

PORT = 8000
URL = f"http://localhost:{PORT}/v1/chat/completions"
MODEL = "gemma4-31b-nvfp4"


def read_spec_metrics():
    try:
        txt = urllib.request.urlopen(f"http://localhost:{PORT}/metrics", timeout=10).read().decode()
    except Exception:
        return None
    out = {}
    for name in ("spec_decode_num_draft_tokens_total",
                 "spec_decode_num_accepted_tokens_total",
                 "generation_tokens_total"):
        tot = 0.0
        for ln in txt.splitlines():
            if name in ln and not ln.startswith("#"):
                try:
                    tot += float(ln.rsplit(" ", 1)[1])
                except ValueError:
                    pass
        out[name] = tot
    return out


def stream_chat(messages, temp):
    body = json.dumps({
        "model": MODEL, "messages": messages, "temperature": temp,
        "max_tokens": 2048, "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    text, usage = [], None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            raw = raw.decode().strip()
            if not raw.startswith("data: "):
                continue
            payload = raw[6:]
            if payload == "[DONE]":
                break
            d = json.loads(payload)
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                tok = ch.get("delta", {}).get("content")
                if tok:
                    if t_first is None:
                        t_first = time.perf_counter()
                    text.append(tok)
                    sys.stdout.write(tok)
                    sys.stdout.flush()
    t_end = time.perf_counter()
    return "".join(text), usage, t0, t_first or t_end, t_end


def main():
    temp = 1.0
    system = None
    messages = []
    print(f"DSpark chat (port {PORT}, temp={temp})  —  /temp N  /sys P  /reset  /quit")
    while True:
        try:
            line = input("\n\033[1m>\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line == "/quit":
            break
        if line == "/reset":
            messages = []
            print("(履歴クリア)")
            continue
        if line.startswith("/temp"):
            temp = float(line.split()[1])
            print(f"(temperature={temp})")
            continue
        if line.startswith("/sys "):
            system = line[5:]
            messages = []
            print("(system 設定+履歴クリア)")
            continue

        messages.append({"role": "user", "content": line})
        send = ([{"role": "system", "content": system}] if system else []) + messages
        m0 = read_spec_metrics()
        try:
            reply, usage, t0, t_first, t_end = stream_chat(send, temp)
        except Exception as e:
            print(f"\n[error] {e}")
            messages.pop()
            continue
        m1 = read_spec_metrics()
        messages.append({"role": "assistant", "content": reply})

        stats = []
        if usage:
            ct = usage.get("completion_tokens", 0)
            gen_t = t_end - t_first
            if ct > 1 and gen_t > 0:
                stats.append(f"\033[92m{ct/gen_t:.1f} tok/s\033[0m ({ct} tok / {gen_t:.2f}s)")
            stats.append(f"TTFT {t_first-t0:.2f}s")
        if m0 and m1:
            dd = m1["spec_decode_num_draft_tokens_total"] - m0["spec_decode_num_draft_tokens_total"]
            da = m1["spec_decode_num_accepted_tokens_total"] - m0["spec_decode_num_accepted_tokens_total"]
            dg = m1["generation_tokens_total"] - m0["generation_tokens_total"]
            if dd > 0 and dg > da:
                stats.append(f"accept_len {dg/(dg-da):.2f} (rate {da/dd:.0%})")
        print("\n\033[90m[" + "  |  ".join(stats) + f"  |  temp {temp}]\033[0m")


if __name__ == "__main__":
    main()
