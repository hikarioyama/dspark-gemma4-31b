#!/usr/bin/env python3
"""DSpark serve ターミナル対話クライアント (ライブ tok/s + accept 色分け)。

★ 生成中: 画面最下行に「瞬間 tok/s」(直近 2 秒窓) をライブ更新。
★ 色分け: 1 verify step で受容されたトークン群 = 1 チャンクを同色表示、4 色循環。
  長い同色帯 = draft が一気に当たった区間。細かい色刻み = draft が外れている区間。
★ 終了後: 平均 tok/s、ピーク瞬間 tok/s、tok/step、TTFT、accept_len (/metrics 差分)。

コマンド: /temp N | /sys P | /reset | /color | /quit
既定 temperature=1.0 (sampling)。/temp 0 で greedy 最高速。
"""
import collections, json, os, shutil, sys, time, urllib.request

PORT = int(os.environ.get("PORT", 8002))
URL = f"http://localhost:{PORT}/v1/chat/completions"
MODEL = "gemma4-31b-nvfp4"

COLORS = ["\033[38;5;81m", "\033[38;5;114m", "\033[38;5;222m", "\033[38;5;213m"]
RESET = "\033[0m"
IS_TTY = sys.stdout.isatty()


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


class StatusBar:
    """画面最下行を tok/s 表示に予約 (scroll region)。TTY でなければ no-op。"""

    def __init__(self):
        self.h = shutil.get_terminal_size().lines
        self.active = False

    def start(self):
        if not IS_TTY or self.h < 6:
            return
        w = sys.stdout.write
        w(f"\033[{self.h};1H\n")        # 最下行へ→scroll して 1 行確保
        w(f"\033[1;{self.h-1}r")        # scroll region = 1..h-1
        w(f"\033[{self.h-1};1H")        # 出力は region 最下から継続
        sys.stdout.flush()
        self.active = True

    def update(self, text):
        if not self.active:
            return
        sys.stdout.write(f"\0337\033[{self.h};1H\033[2K\033[7m {text} \033[0m\0338")
        sys.stdout.flush()

    def stop(self):
        if not self.active:
            return
        w = sys.stdout.write
        w(f"\0337\033[{self.h};1H\033[2K\0338")  # 最下行クリア
        w("\033[r")                               # region 解除 (cursor homes)
        w(f"\033[{self.h-1};1H")                  # 続きは元の位置感で
        sys.stdout.flush()
        self.active = False


def stream_chat(messages, temp, colorize=True):
    body = json.dumps({
        "model": MODEL, "messages": messages, "temperature": temp,
        "max_tokens": 8192, "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    finish = None
    text, usage = [], None
    step = 0
    peak = 0.0
    window = collections.deque()      # (time, cumulative completion tokens)
    bar = StatusBar()
    bar.start()
    last_bar = 0.0
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                raw = raw.decode().strip()
                if not raw.startswith("data: "):
                    continue
                payload = raw[6:]
                if payload == "[DONE]":
                    break
                d = json.loads(payload)
                now = time.perf_counter()
                if d.get("usage"):
                    usage = d["usage"]
                    window.append((now, usage.get("completion_tokens", 0)))
                    while len(window) > 2 and now - window[0][0] > 2.0:
                        window.popleft()
                for ch in d.get("choices", []):
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                    tok = ch.get("delta", {}).get("content")
                    if tok:
                        if t_first is None:
                            t_first = now
                        text.append(tok)
                        if colorize:
                            sys.stdout.write(COLORS[step % len(COLORS)] + tok + RESET)
                        else:
                            sys.stdout.write(tok)
                        sys.stdout.flush()
                        step += 1
                # 瞬間 tok/s (直近 2 秒窓)
                if len(window) >= 2:
                    dt = window[-1][0] - window[0][0]
                    dtok = window[-1][1] - window[0][1]
                    if dt > 0.08 and dtok > 0:
                        rate = dtok / dt
                        peak = max(peak, rate)
                        if now - last_bar > 0.15:
                            bar.update(f"⚡ {rate:6.1f} tok/s (now)   peak {peak:6.1f}   {window[-1][1]} tok   temp {temp}")
                            last_bar = now
    finally:
        bar.stop()
    t_end = time.perf_counter()
    return "".join(text), usage, t0, t_first or t_end, t_end, step, peak, finish


def main():
    temp = 1.0
    system = None
    messages = []
    colorize = True
    print(f"DSpark chat (port {PORT}, temp={temp})  —  最下行 = 瞬間 tok/s (直近2秒窓)")
    print("  /temp N   /sys P   /reset   /color   /quit")
    print("  同じ色の帯 = 1回の verify でまとめて受容されたトークン")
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
        if line == "/color":
            colorize = not colorize
            print(f"(色分け {'ON' if colorize else 'OFF'})")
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
            reply, usage, t0, t_first, t_end, steps, peak, finish = stream_chat(send, temp, colorize)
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
                stats.append(f"\033[92m平均 {ct/gen_t:.1f} tok/s\033[0m")
            if peak > 0:
                stats.append(f"ピーク {peak:.1f} tok/s")
            if steps > 0 and ct:
                stats.append(f"tok/step {ct/steps:.2f}")
            stats.append(f"{ct} tok / {t_end-t_first:.2f}s  TTFT {t_first-t0:.2f}s")
        if m0 and m1:
            dd = m1["spec_decode_num_draft_tokens_total"] - m0["spec_decode_num_draft_tokens_total"]
            da = m1["spec_decode_num_accepted_tokens_total"] - m0["spec_decode_num_accepted_tokens_total"]
            dg = m1["generation_tokens_total"] - m0["generation_tokens_total"]
            if dd > 0 and dg > da:
                stats.append(f"accept_len {dg/(dg-da):.2f}")
        if finish == "length":
            stats.append("\033[91mmax_tokens打ち切り\033[0m")
        print("\n\033[90m[" + "  |  ".join(stats) + f"  |  temp {temp}]\033[0m")


if __name__ == "__main__":
    main()
