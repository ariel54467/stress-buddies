"""Three sample lecture decks written for this project (no copyrighted slides needed), rendered to PDF.

They look like typical NTHU EECS slides: 16:9 pages, a big title, bullets, a footer with the course name
and page number, one figure-only page. One deck is English, one mixes English terms with 中文
explanations, one is mostly 中文. Used by the tests, the retrieval evaluation (retrieval_check.csv) and
the demo notebook.

    uv run python -m stressbuddies.notes.sample_lectures      # writes data/samples/*.pdf
"""

from __future__ import annotations

import html
from pathlib import Path

from stressbuddies.paths import DATA

SAMPLES_DIR = DATA / "samples"

DECKS: dict[str, dict] = {
    "laplace": {
        "course": "signals",
        "title": "Signals and Systems 訊號與系統 · Lecture 6",
        "footer": "Signals and Systems · Lecture 6",
        "slides": [
            {"kind": "title", "title": "Lecture 6: The Laplace Transform 拉普拉斯轉換",
             "bullets": ["Signals and Systems 訊號與系統", "Department of Electrical Engineering · Fall 2026"]},
            {"title": "Outline 大綱", "bullets": [
                "Why Laplace? 為什麼需要拉普拉斯轉換",
                "Definition and region of convergence (ROC) 定義與收斂區",
                "Transform pairs and properties 常用轉換對與性質",
                "Inverse transform by partial fractions 部分分式",
                "Transfer function, poles and zeros 轉移函數、極點與零點",
                "Causality and stability 因果性與穩定性"]},
            {"title": "Why Laplace transform? 為什麼需要拉普拉斯轉換", "bullets": [
                "The Fourier transform does not exist for many signals, e.g. x(t) = e^(2t) u(t) grows without "
                "bound 訊號發散時傅立葉轉換不存在",
                "Laplace multiplies x(t) by e^(−σt) first, so many more signals converge 先乘上 e^(−σt) 讓積分收斂",
                "Turns linear differential equations into algebraic equations 微分方程變成代數方程",
                "s = σ + jω is a complex frequency 複數頻率"]},
            {"title": "Definition 定義", "bullets": [
                "Bilateral (雙邊) Laplace transform: X(s) = ∫ from −∞ to ∞ of x(t) e^(−st) dt",
                "Unilateral (單邊) Laplace transform: X(s) = ∫ from 0⁻ to ∞ of x(t) e^(−st) dt, used for causal "
                "signals and initial conditions 初始條件",
                "The Fourier transform is X(s) on the jω-axis (σ = 0), if the ROC includes the jω-axis",
                "Notation: x(t) ↔ X(s)"]},
            {"title": "Region of Convergence (ROC) 收斂區", "bullets": [
                "ROC = the set of s for which the Laplace integral converges 使積分收斂的 s 的集合",
                "Convergence depends only on σ = Re{s}, so the ROC is a vertical strip in the s-plane 垂直帶狀區域",
                "The ROC never contains a pole 收斂區內不會有極點",
                "Right-sided signal 右邊訊號 → ROC is a right half-plane, to the right of the rightmost pole",
                "Left-sided signal 左邊訊號 → left half-plane; two-sided signal 雙邊訊號 → a strip between poles"]},
            {"title": "Same X(s), different ROC 同一個 X(s)，不同的 ROC", "bullets": [
                "x1(t) = e^(−at) u(t) ↔ X(s) = 1/(s + a), ROC: Re{s} > −a",
                "x2(t) = −e^(−at) u(−t) ↔ X(s) = 1/(s + a), ROC: Re{s} < −a",
                "Same algebraic expression, different signals 代數式一樣，訊號卻不同",
                "Always state the ROC together with X(s) 一定要寫出 ROC"]},
            {"title": "Common transform pairs 常用轉換對", "bullets": [
                "δ(t) ↔ 1, ROC: all s",
                "u(t) ↔ 1/s, Re{s} > 0",
                "t u(t) ↔ 1/s², Re{s} > 0",
                "e^(−at) u(t) ↔ 1/(s + a), Re{s} > −a",
                "cos(ω0 t) u(t) ↔ s/(s² + ω0²), Re{s} > 0",
                "sin(ω0 t) u(t) ↔ ω0/(s² + ω0²), Re{s} > 0"]},
            {"title": "Properties 性質 (1)", "bullets": [
                "Linearity 線性: a x1(t) + b x2(t) ↔ a X1(s) + b X2(s), ROC contains R1 ∩ R2",
                "Time shift 時間平移: x(t − t0) ↔ e^(−s t0) X(s), same ROC",
                "Shift in s 頻率平移: e^(s0 t) x(t) ↔ X(s − s0), ROC shifted by Re{s0}",
                "Time scaling 時間縮放: x(at) ↔ (1/|a|) X(s/a)"]},
            {"title": "Properties 性質 (2)", "bullets": [
                "Differentiation in time 時域微分: dx(t)/dt ↔ s X(s)",
                "Unilateral version: dx/dt ↔ s X(s) − x(0⁻), so initial conditions appear automatically",
                "Integration 積分: ∫ from −∞ to t of x(τ) dτ ↔ X(s)/s",
                "Convolution 摺積: x1(t) * x2(t) ↔ X1(s) X2(s): convolution becomes multiplication 摺積變乘法"]},
            {"title": "Initial and final value theorems 初值與終值定理", "bullets": [
                "Assume x(t) = 0 for t < 0 and no impulses at t = 0",
                "Initial value 初值: x(0⁺) = lim s→∞ of s X(s)",
                "Final value 終值: lim t→∞ of x(t) = lim s→0 of s X(s)",
                "The final value theorem is only valid if all poles of s X(s) are in the left half-plane "
                "只有在極點都在左半平面時才能用",
                "Example: X(s) = 1/(s(s + 2)) → final value = 1/2"]},
            {"title": "Inverse transform: partial fractions 部分分式", "bullets": [
                "Write X(s) = N(s)/D(s) and factor D(s) into its poles p_i",
                "X(s) = Σ A_i/(s − p_i), residue 留數 A_i = (s − p_i) X(s) evaluated at s = p_i",
                "Use the table and the ROC to choose right-sided or left-sided terms",
                "Example: X(s) = (s + 3)/((s + 1)(s + 2)) = 2/(s + 1) − 1/(s + 2)",
                "With ROC Re{s} > −1: x(t) = (2e^(−t) − e^(−2t)) u(t)"]},
            {"title": "Transfer function 轉移函數 H(s)", "bullets": [
                "LTI system: y(t) = h(t) * x(t) → Y(s) = H(s) X(s)",
                "H(s) is the Laplace transform of the impulse response h(t) 脈衝響應",
                "For a linear constant-coefficient differential equation (LCCDE): H(s) = (Σ b_k s^k)/(Σ a_k s^k)",
                "Example: y'' + 3y' + 2y = x(t) → H(s) = 1/(s² + 3s + 2) = 1/((s + 1)(s + 2))"]},
            {"title": "Poles and zeros 極點與零點", "bullets": [
                "Zeros 零點: roots of the numerator, where H(s) = 0",
                "Poles 極點: roots of the denominator, where H(s) → ∞",
                "Pole-zero plot 極零圖: × marks poles, ○ marks zeros on the s-plane",
                "Each pole p gives a natural mode e^(pt) in the response 自然響應"]},
            {"title": "Causality and stability 因果性與穩定性", "bullets": [
                "Causal 因果: h(t) = 0 for t < 0 → ROC is a right half-plane",
                "BIBO stable 穩定: the ROC includes the jω-axis",
                "Causal and stable ⇔ all poles in the left half-plane, Re{p} < 0 所有極點都在左半平面",
                "Example: causal H(s) = 1/(s − 1) has a pole at s = 1 → unstable 不穩定"]},
            {"kind": "figure", "title": "", "bullets": []},  # a pole-zero plot drawn without any text
            {"title": "Summary 重點整理", "bullets": [
                "Laplace transform = Fourier transform of x(t) e^(−σt)",
                "Always give the ROC: the same X(s) can belong to different signals",
                "Convolution ↔ multiplication, d/dt ↔ multiply by s",
                "Inverse transform: partial fractions + table + ROC",
                "Causal and stable ⇔ all poles in the left half-plane"]},
        ],
    },
    "opamp": {
        "course": "electronics",
        "title": "Electronics I · Lecture 4: Operational Amplifiers",
        "footer": "Electronics I · Lecture 4",
        "slides": [
            {"kind": "title", "title": "Lecture 4: Operational Amplifiers (Op-Amps)",
             "bullets": ["Electronics I", "Fall 2026"]},
            {"title": "Outline", "bullets": [
                "The ideal op-amp and the golden rules",
                "Inverting and non-inverting amplifiers",
                "Buffer, summing and difference amplifiers",
                "Integrators and differentiators",
                "Non-ideal behaviour: finite gain, bandwidth, slew rate, offsets"]},
            {"title": "The ideal op-amp", "bullets": [
                "Output v_O = A (v+ − v−), where A is the open-loop gain",
                "Infinite open-loop gain A",
                "Infinite input impedance: no current flows into the input terminals",
                "Zero output impedance and infinite bandwidth"]},
            {"title": "Golden rules (with negative feedback)", "bullets": [
                "Rule 1: no current flows into either input terminal",
                "Rule 2: with negative feedback, the output adjusts so that v+ = v− (virtual short)",
                "The virtual short is not a real short circuit: the two inputs are at the same voltage but no "
                "current flows between them",
                "Without negative feedback (e.g. a comparator) rule 2 does not apply"]},
            {"title": "Inverting amplifier", "bullets": [
                "Input v_I through R1 to the inverting input; feedback resistor R2 from the output to the "
                "inverting input",
                "Non-inverting input grounded, so the inverting input is a virtual ground",
                "Closed-loop gain: v_O / v_I = −R2 / R1",
                "Input resistance = R1, so R1 cannot be too small"]},
            {"title": "Non-inverting amplifier", "bullets": [
                "Input v_I applied to the non-inverting input",
                "R1 from the inverting input to ground, R2 from the output to the inverting input",
                "Closed-loop gain: v_O / v_I = 1 + R2 / R1",
                "Very high input resistance (ideally infinite)"]},
            {"title": "Voltage follower (unity-gain buffer)", "bullets": [
                "Output connected directly to the inverting input: v_O = v_I, gain = 1",
                "Draws almost no current from the source but can drive a low-resistance load",
                "Used as an impedance buffer between a high-impedance source and a low-impedance load"]},
            {"title": "Summing amplifier", "bullets": [
                "Several inputs, each through its own resistor, into the virtual ground",
                "v_O = −R_f (v1/R1 + v2/R2 + v3/R3)",
                "With R1 = R2 = R3 = R_f the output is the inverted sum −(v1 + v2 + v3)",
                "Applications: audio mixers, weighted sums in DACs"]},
            {"title": "Difference amplifier", "bullets": [
                "Amplifies the difference v2 − v1 and rejects the common-mode voltage",
                "With R4/R3 = R2/R1: v_O = (R2/R1)(v2 − v1)",
                "Common-mode rejection ratio: CMRR = |differential gain / common-mode gain|, often in dB",
                "Resistor mismatch lowers the CMRR; instrumentation amplifiers do better"]},
            {"title": "Integrator and differentiator", "bullets": [
                "Integrator: capacitor C in the feedback path, resistor R at the input",
                "v_O(t) = −(1/RC) ∫ v_I(t) dt (plus the initial capacitor voltage)",
                "Differentiator: capacitor at the input, resistor in the feedback path: v_O = −RC dv_I/dt",
                "A differentiator's gain grows with frequency, so it amplifies high-frequency noise"]},
            {"title": "Finite open-loop gain", "bullets": [
                "Real op-amps have a large but finite gain A (e.g. 10^5)",
                "Inverting amplifier: G = −(R2/R1) / (1 + (1 + R2/R1)/A)",
                "If A ≫ 1 + R2/R1 the ideal gain −R2/R1 is recovered",
                "Feedback factor β = R1/(R1 + R2); loop gain = Aβ"]},
            {"title": "Gain-bandwidth product", "bullets": [
                "Open-loop gain rolls off at −20 dB/decade above the first pole",
                "Unity-gain frequency f_t = A0 · f_b (the gain-bandwidth product)",
                "Non-inverting amplifier: closed-loop bandwidth f_3dB = f_t / (1 + R2/R1)",
                "Example: f_t = 1 MHz and closed-loop gain 10 → f_3dB ≈ 100 kHz"]},
            {"title": "Slew rate", "bullets": [
                "Slew rate SR = maximum rate of change of the output voltage, in V/µs",
                "A large, fast input makes the output change at SR instead of following the input",
                "Full-power bandwidth: f_M = SR / (2π V_Omax)",
                "Slew-rate limiting turns a sine wave into a triangle-like wave"]},
            {"title": "DC imperfections: offset and bias", "bullets": [
                "Input offset voltage V_OS: the output is not zero when both inputs are grounded",
                "Input bias currents I_B1, I_B2 flow into the inputs; offset current I_OS = |I_B1 − I_B2|",
                "In an inverting amplifier, add R3 = R1 ∥ R2 between the non-inverting input and ground to "
                "cancel the bias-current effect",
                "Coupling capacitors block DC but need a DC path for the bias currents"]},
            {"title": "Summary", "bullets": [
                "Ideal op-amp + negative feedback: virtual short, no input current",
                "Inverting gain −R2/R1; non-inverting gain 1 + R2/R1; follower gain 1",
                "Summing, difference, integrator and differentiator circuits",
                "Real limits: finite gain, gain-bandwidth product, slew rate, offset voltage and bias currents"]},
        ],
    },
    "hashing": {
        "course": "data-structures",
        "title": "資料結構 Data Structures · 第 7 講：雜湊",
        "footer": "資料結構 · 第 7 講",
        "slides": [
            {"kind": "title", "title": "第 7 講：雜湊 Hashing",
             "bullets": ["資料結構 Data Structures", "2026 秋季"]},
            {"title": "大綱", "bullets": [
                "雜湊表與雜湊函數", "字串雜湊與 Rabin–Karp", "碰撞處理：鏈結法、開放定址法",
                "負載因子與 rehashing", "通用雜湊與應用"]},
            {"title": "為什麼要用雜湊？", "bullets": [
                "目標：搜尋、插入、刪除的平均時間都是 O(1)",
                "直接定址 direct addressing：用 key 當陣列索引，但 key 的範圍很大時太浪費記憶體",
                "雜湊表 hash table：用雜湊函數 h(k) 把 key 映射到 m 個 bucket 之一"]},
            {"title": "雜湊函數 Hash function", "bullets": [
                "好的雜湊函數：計算快、分布均勻、盡量減少碰撞",
                "除法法 division method：h(k) = k mod m，m 最好選不接近 2 的次方的質數",
                "乘法法 multiplication method：h(k) = ⌊m (kA mod 1)⌋，Knuth 建議 A ≈ (√5 − 1)/2 ≈ 0.618"]},
            {"title": "字串雜湊與 Rabin–Karp", "bullets": [
                "多項式雜湊 polynomial hash：h(s) = (s0·p^(n−1) + s1·p^(n−2) + … + s(n−1)) mod m",
                "用 Horner's rule 可以在 O(n) 時間算出",
                "Rolling hash：視窗往右移一格時，用 O(1) 更新雜湊值",
                "Rabin–Karp 字串搜尋：先比雜湊值，相同時再逐字比對，平均時間 O(n + k)，k 是模式字串長度"]},
            {"title": "碰撞 Collision", "bullets": [
                "碰撞：兩個不同的 key 被映射到同一個 bucket，h(k1) = h(k2)",
                "鴿籠原理：key 的數量多於 bucket 數 m 時，碰撞一定會發生",
                "生日問題：m = 365 時，只要 23 個 key，發生碰撞的機率就超過 50%",
                "所以重點不是避免碰撞，而是如何處理碰撞"]},
            {"title": "鏈結法 Separate chaining", "bullets": [
                "每個 bucket 存一個 linked list，碰撞的元素串在同一條串列上",
                "平均搜尋時間 O(1 + α)，α 是負載因子",
                "刪除很簡單：從串列中移除節點即可",
                "缺點：指標需要額外記憶體，cache 效能較差"]},
            {"title": "開放定址法 Open addressing", "bullets": [
                "所有元素都存在表裡；碰撞時依照探測序列 probe sequence 找下一個空位",
                "線性探測 linear probing：h(k, i) = (h(k) + i) mod m，容易形成主要群聚 primary clustering",
                "二次探測 quadratic probing：h(k, i) = (h(k) + c1·i + c2·i²) mod m，會有次要群聚 secondary "
                "clustering",
                "雙重雜湊 double hashing：h(k, i) = (h1(k) + i·h2(k)) mod m，h2(k) 必須與 m 互質"]},
            {"title": "開放定址法的刪除", "bullets": [
                "不能直接把格子清空：會切斷探測序列，後面的 key 會找不到",
                "改用墓碑 tombstone（標記為 DELETED）",
                "搜尋時跳過墓碑繼續探測；插入時可以重複使用墓碑的位置",
                "墓碑太多會拖慢搜尋，需要定期 rehash 清掉"]},
            {"title": "負載因子 Load factor", "bullets": [
                "負載因子 α = n / m（元素個數 / bucket 個數）",
                "開放定址法必須 α < 1；不成功搜尋的期望探測次數約 1/(1 − α)",
                "成功搜尋的期望探測次數約 (1/α) ln(1/(1 − α))",
                "實務上 α 超過約 0.7 就擴大表格"]},
            {"title": "Rehashing 重新雜湊", "bullets": [
                "α 超過門檻時，配置大約兩倍大的新表，把所有 key 重新雜湊放進去",
                "一次 rehash 要 O(n) 時間",
                "因為表格大小每次加倍，攤銷分析 amortized analysis 下每次插入仍是 O(1)"]},
            {"title": "通用雜湊 Universal hashing", "bullets": [
                "從一族雜湊函數中隨機挑一個，讓對手無法刻意製造大量碰撞",
                "例：h(k) = ((a·k + b) mod p) mod m，p 是大於所有 key 的質數，a ∈ {1, …, p−1}，b ∈ {0, …, p−1}",
                "保證：任兩個不同的 key 碰撞的機率 ≤ 1/m"]},
            {"title": "雜湊的應用", "bullets": [
                "字典 / 符號表：Python dict、C++ unordered_map",
                "快取 cache、資料去重 deduplication",
                "布隆過濾器 Bloom filter：k 個雜湊函數 + bit array；可能有 false positive，但不會有 false negative",
                "密碼學雜湊（如 SHA-256）目標不同：要求抗碰撞 collision resistance，而不是速度"]},
            {"title": "時間複雜度整理", "bullets": [
                "搜尋：平均 O(1)，最壞 O(n)",
                "插入：平均（攤銷）O(1)，最壞 O(n)",
                "刪除：平均 O(1)，最壞 O(n)",
                "最壞情況：所有 key 都碰撞到同一個 bucket"]},
            {"title": "重點整理", "bullets": [
                "雜湊表：平均 O(1) 的搜尋、插入、刪除",
                "碰撞一定會發生：用鏈結法或開放定址法處理",
                "控制負載因子 α，超過門檻就 rehash",
                "通用雜湊防止刻意製造的碰撞；Bloom filter 不會有 false negative"]},
        ],
    },
}

_CSS = """
* { font-family: sans-serif; color: #1d2733; }
h1 { font-size: 30px; margin: 0 0 18px 0; }
h1.cover { font-size: 38px; margin-top: 150px; text-align: center; }
p.sub { font-size: 22px; text-align: center; color: #555555; margin: 6px 0; }
li { font-size: 19px; margin-bottom: 9px; line-height: 1.25; }
"""


def _draw_pole_zero_plot(page) -> None:
    """A figure with no text at all (like a pasted image): axes, two poles (x) and a zero (o)."""
    import pymupdf

    shape = page.new_shape()
    cx, cy = 480, 270
    shape.draw_line((cx - 300, cy), (cx + 300, cy))  # real axis
    shape.draw_line((cx, cy - 220), (cx, cy + 220))  # imaginary axis
    for px, py in ((cx - 160, cy - 90), (cx - 160, cy + 90)):  # poles
        shape.draw_line((px - 12, py - 12), (px + 12, py + 12))
        shape.draw_line((px - 12, py + 12), (px + 12, py - 12))
    shape.draw_circle((cx + 120, cy), 12)  # zero
    shape.finish(color=(0.15, 0.2, 0.3), width=2.5)
    shape.commit()
    page.draw_rect(pymupdf.Rect(cx - 320, cy - 235, cx + 320, cy + 235), color=(0.8, 0.8, 0.8), width=1)


def build_deck_pdf(key: str, path: str | Path) -> Path:
    """Render deck `key` to a PDF at `path` (16:9 slides, footer with the course and page number)."""
    import pymupdf

    deck = DECKS[key]
    doc = pymupdf.open()
    doc.set_metadata({"title": deck["title"], "creator": "Stress Buddies sample lectures"})
    for i, slide in enumerate(deck["slides"], start=1):
        page = doc.new_page(width=960, height=540)
        kind = slide.get("kind", "content")
        if kind == "figure":
            _draw_pole_zero_plot(page)
        elif kind == "title":
            body = f'<h1 class="cover">{html.escape(slide["title"])}</h1>' + "".join(
                f'<p class="sub">{html.escape(b)}</p>' for b in slide["bullets"])
            page.insert_htmlbox(pymupdf.Rect(50, 20, 910, 500), body, css=_CSS)
        else:
            body = f"<h1>{html.escape(slide['title'])}</h1><ul>" + "".join(
                f"<li>{html.escape(b)}</li>" for b in slide["bullets"]) + "</ul>"
            page.insert_htmlbox(pymupdf.Rect(50, 30, 910, 495), body, css=_CSS)
        if kind != "title":  # footer: course on the left, page number on the right
            page.insert_htmlbox(pymupdf.Rect(50, 508, 700, 532),
                                f'<p style="font-size:11px;color:#888888">{html.escape(deck["footer"])}</p>', css=_CSS)
            page.insert_htmlbox(pymupdf.Rect(860, 508, 910, 532),
                                f'<p style="font-size:11px;color:#888888;text-align:right">{i}</p>', css=_CSS)
    doc.subset_fonts()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path, garbage=4, deflate=True)
    doc.close()
    return path


def build_all(out_dir: str | Path = SAMPLES_DIR) -> dict[str, Path]:
    return {key: build_deck_pdf(key, Path(out_dir) / f"{key}.pdf") for key in DECKS}


if __name__ == "__main__":
    for key, p in build_all().items():
        print(f"{key:8s} -> {p} ({p.stat().st_size / 1024:.0f} KB, {len(DECKS[key]['slides'])} pages)")
