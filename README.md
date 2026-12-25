# unknownuniform-lab

Lấy mẫu từ một bộ sinh đều chưa biết cỡ: các mô hình exact quanh bài toán
subset độc lập xác suất `k/n`.

**English summary.** Exact small-scale models around sampling a subset of an
unknown-size set `V` (`|V| = n` unknown) so that each element is included
independently with probability `k/n`, using uniform draws from `V` and fair
bits. We prove/compute: a trivial expected-draw lower bound `k` (and
`p·n` for fixed inclusion probability `p`, hence impossibility with finite
expected draws); why non-adaptive Poisson schemes cannot be exact (the
count-based inclusion rule is forced to be the unbounded linear rule
`k·c/λ`; mixed-Poisson distinct-inclusion is capped by Jensen); how close
they get anyway (independence exact by Poisson splitting, truncated-linear
rule at λ=5 expected draws has worst marginal relative error 2.48% over
`n ≥ 2`, 1.5% after a boost); finite-`n` exact matching inside the Poisson
class and its escape from `[0,1]`; dependence error of fixed-`t`-draw
schemes; the known-`n` benchmark (≈`k` expected draws); and collision
factories. Standard library only; rational quantities are exact
`Fraction`s, Poisson series are floats truncated below 1e-18.

## Nguồn và phạm vi

- Bài báo: Romaric Duvignau, *Sampling from an Unknown Uniform Generator*,
  arXiv:2612.39867 (nộp 23/12/2026), https://arxiv.org/abs/2612.39867.
- Lab này **chỉ đọc abstract**: không tái lập thuật toán/pseudocode/chứng
  minh của bài báo (cần toàn văn). Abstract khẳng định lấy mẫu được subset
  độc lập xác suất `k/n` với kỳ vọng tối đa `(e²+3)k/2 − 1 + O(1/n)` lần
  rút, và lấy mẫu exact `Binomial(n, p)` với `p` cố định là không thể.
  Lab tự hình thức hoá các mô hình xung quanh để đo giá của việc không
  biết `n`, và vì sao tính thích ứng (dùng va chạm để suy ra thông tin về
  `n`) là không tránh khỏi cho tính exact.

## Mô hình của lab

`V` hữu hạn, `|V| = n` chưa biết. Sampler rút đều từ `V` (có hoàn lại) và
tung bit công bằng độc lập, rồi xuất subset `S ⊆ V`. Mục tiêu: mỗi phần tử
vào `S` độc lập xác suất `k/n` (`k` cố định), tức `|S| ~ Binomial(n, k/n)`
và `S` đối xứng. Phần tử chưa từng được rút thì không gọi tên được nên
không thể nằm trong `S`.

## Phát hiện chính

1. **Cận dưới kỳ vọng rút.** `|S| ≤` số phần tử phân biệt đã rút `≤` số
   lần rút, mà `E|S| = k`, nên mọi sampler exact có `E[#rút] ≥ k`. Nếu xác
   suất vào cố định là `p` (không phụ thuộc `n`) thì
   `p ≤ P(phần tử từng được rút) ≤ E[#rút]/n`, tức `E[#rút] ≥ p·n` với mọi
   `n`: không sampler kỳ vọng hữu hạn nào đúng cho mọi `n` — dạng kỳ vọng
   của khẳng định không thể `Binomial(n, p)` trong abstract. Hằng số của
   bài báo `(e²+3)/2 ≈ 5,1945` mỗi đơn vị `k` (số hạng chính
   `5,1945k − 1`): `k=1` là 4,1945 so cận dưới 1.
2. **Một lần rút là exact ở biên, sai hoàn toàn ở độc lập.** Rút một phần
   tử và nhận nó: biên đúng `1/n`, nhưng hai phần tử không bao giờ cùng
   vào (mục tiêu `1/n²`), `|S| = 1` chắc chắn nên TV tới
   `Binomial(n, 1/n)` là `1 − P(Bin = 1)`: 0,500 tại `n=2`, 0,613 tại
   `n=10`, tiến tới `1 − 1/e ≈ 0,632`.
3. **Rút cố định `t` lần vẫn phụ thuộc âm.** Rút `t` lần, nhận mỗi phần tử
   phân biệt với xác suất `q` chỉnh cho biên đúng `1/n` (phải biết `n`):
   tỉ số `P(cả hai vào)/(1/n)²` luôn `< 1`, tăng theo `t`:
   `n=100`: 0 / 0,505 / 0,673 / 0,808 / 0,909 / 0,959 tại
   `t = 1/2/3/5/10/20`. Độc lập chỉ đạt ở giới hạn `t → ∞`, `q → 1/n`.
4. **Poisson: độc lập exact, biên lệch.** Rút số lần `Poisson(λ)`: theo
   Poisson splitting, số lần xuất hiện của từng phần tử độc lập
   `Poisson(λ/n)`, nên mọi luật nhận theo số đếm `f(c)` (bit riêng từng
   phần tử) cho **độc lập exact**; chỉ biên có thể sai.
   - Nhận iff đã thấy (`λ=1`): biên `1 − e^(−1/n) < 1/n`, sai số tương đối
     `−21,3% / −9,4% / −4,8% / −0,50%` tại `n = 2/5/10/100` (≈ `−1/(2n)`).
   - Nhận iff số đếm lẻ còn tệ hơn (−36,8% tại `n=2`, `λ=1`).
   - Luật tuyến tính cắt cụt `f(c) = min(kc/λ, 1)` với `λ = 5k` lần rút
     kỳ vọng: sai số tương đối biên tệ nhất trên `n ≥ 2k` là **−2,48%**
     (tại `n = 2k`), −0,07% tại `n = 5k`, ~0 từ `n = 10k`; TV cỡ tập tại
     `n = 10k` chỉ ~1–3×10⁻⁵. Boost `f(c) = min(αc/λ, 1)`, `α = 1,015`
     (grid search) hạ sai số tệ nhất trên `n ∈ [2,300]` xuống **1,50%**
     tại `λ = 5` và cả `λ = 5,1945`. Tức scheme không thích ứng tốn số lần
     rút cỡ hằng số bài báo đã gần exact — phần exact còn lại nằm ở `n`
     nhỏ, nơi va chạm lộ thông tin.
   - Biên `n = k` (mục tiêu xác suất vào 1, xuất toàn bộ `V`): mọi scheme
     Poisson kỳ vọng hữu hạn đều hụt, sai số −17,5% tại `λ = 5k`; đây là
     ca biên tách khỏi miền `n ≥ 2k` ở trên.
5. **Vì sao Poisson không thích ứng không thể exact.**
   - Luật theo số đếm: `E[f(Poisson(μ))] = (k/λ)μ` với `μ = λ/n` cho vô
     hạn `n` ép đẳng thức chuỗi lũy thừa
     `Σ f(c) μ^c/c! = (k/λ) μ e^μ`, nên `f(c) = kc/λ` mọi `c` — vượt 1 khi
     `c > λ/k`, không phải xác suất. Cắt cụt ở mục 4 là đúng chỗ gãy này.
   - Tổng rút hỗn hợp `Λ` + nhận iff đã thấy: biên
     `E[1 − e^(−Λ/n)]`; `n` lớn ép `E[Λ] = k`, nhưng Jensen chặn biên tại
     `n = k` bởi `1 − e^(−1) ≈ 0,632 < 1`. Khớp exact riêng `n = 2` bằng
     `Λ ∈ {1,3}` cần `E[Λ] = 1,556`, và biên tại `n` lớn vượt mục tiêu
     đúng hệ số 1,556.
   - Khớp exact hữu hạn: giải `f(1..m)` cho biên đúng tại `n = 2..m+1`
     (`λ=1`, đuôi `f(c>m)=1`): nghiệm tiến về luật ép `f(c) = c` và rời
     `[0,1]` ngay (`m=7`: `f ≈ [1, 2, 3, 4, 5,01, 5,82, 8,71]`), trong khi
     sai số tại `n` kế tiếp gần như 0 — exact trên hữu hạn `n` mua bằng
     "xác suất" âm/vượt 1 ở số đếm lớn.
6. **Giá của việc không biết `n`.** Nếu biết `n`: tung bit lấy
   `S ~ Binomial(n, k/n)` rồi rút tới khi thấy đủ `|S|` phần tử phân biệt
   tốn kỳ vọng chỉ hơi trên `k` (`k=1`: 1,116 / 1,054 / 1,005 / 1,0005 tại
   `n = 5/10/100/1000`). Không biết `n`, số hạng chính của bài báo là
   `5,1945k − 1`: cái giá xấp xỉ hệ số 4–5 lần, và cận dưới `k` cho thấy
   không thể rẻ hơn mức biết-`n` về bậc.
7. **Va chạm đắt hơn subset.** Sự kiện Bernoulli(`1/n`) bằng cặp rút rời
   nhau chờ cặp trùng tốn kỳ vọng `2n` lần rút; thời gian lặp đầu tiên kỳ
   vọng exact `Σ (n)_t/n^t` (2,5 tại `n=2`; 4,66 tại `n=10`; 13,21 tại
   `n=100`, so `√(πn/2) = 12,53`). Subset độc lập `k/n` tốn `O(k)` theo
   bài báo — rẻ hơn hẳn việc chế một sự kiện `1/n` bằng va chạm ngây thơ.
   Cỡ tập giới hạn: TV(`Binomial(n,1/n)`, `Poisson(1)`) = 0,158 / 0,062 /
   0,029 / 0,0028 tại `n = 2/5/10/100`.

## Chạy

```bash
python3 -m unittest discover -s tests   # 27 test
python3 -m benchmarks.bench             # 10 bảng, ~7 giây
```

Thư viện chuẩn thuần. Đại lượng hữu tỉ là `Fraction` exact; chuỗi Poisson
là float cắt khi số hạng < 1e-18.

## Giới hạn / việc tiếp

- Chưa đọc toàn văn: thuật toán exact `5,1945k` của bài báo, điều kiện
  cần/đủ cho họ phân phối tổng quát và sampler hỗ trợ đếm được chưa tái
  lập; các khẳng định của bài báo ở trên là của tác giả.
- Lớp không thích ứng đã xét là Poisson theo số đếm và tổng hỗn hợp;
  sampler thích ứng tối ưu cho tập hữu hạn các `n` (DP trên trạng thái
  phân biệt/va chạm) chưa làm.
- Tối ưu `f(c)` bằng LP (thay vì họ cắt cụt/boost một tham số) và scheme
  hai giai đoạn dùng va chạm để phát hiện `n` nhỏ rồi chuyển luật là
  hướng v0.2.

## Giấy phép

MIT — xem `LICENSE`.
