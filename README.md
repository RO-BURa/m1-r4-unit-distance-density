# m₁(ℝ⁴) ≤ 0.070738457 — 4차원 공간의 색칠수는 15 이상

주장: 단위거리를 피하는 ℝ⁴의 가측집합의 상밀도는 **0.070738457 이하**다. 1/14 ≈ 0.071429보다 작으므로
가측 색칠수 χ_m(ℝ⁴) ≥ 15. Davies(arXiv:2610.12301, 정리 1.1)에 따르면 ℝ⁴에서 χ(ℝ⁴) = χ_m(ℝ⁴)이므로 보통 색칠수도 χ(ℝ⁴) ≥ 15.

상태: 기계 검증된 인증서. 서로 독립인 검증기 2개(`verify4.py`, `indep/verify_indep.py`)가 같은 값을 낸다.
수학자 검토는 받지 않음. 작성일 2026-12-22 (KST). 계산과 문서 작성에 AI Assistant를 사용함.

*English summary.* A Lagrangian (dual) certificate for a single-anchored relaxation in R^4: the conditional triple density
m_ij(c) of points on spheres of radii r_i, r_j around an occupied anchor is expanded in Gegenbauer polynomials of S^3
(P_l = U_l/(l+1), up to degree L = 24, explicit tail bounds beyond), with Boolean inequalities tested against Bernstein
polynomials of degree K = 20 (weight sqrt(1-c^2)), positive semidefinite moment matrices, Bessel bridges
(w_l(x) = 2 J_{l+1}(x)/x) to the pair correlation, F(1) = 0 and F'(1) = 0. Sixteen radii.
`python3 verify4.py cert.json` (about 14 minutes) prints `upper density <= 0.070738457`; the independently written
`python3 indep/verify_indep.py cert.json` (about 1-2 minutes) rebuilds every constraint from its tag, uses its own kernel
check, and prints `<= 0.070738456`. Since 1/0.070738457 = 14.14, the measurable chromatic number of R^4 is at least 15,
and by Davies' theorem so is the chromatic number. Previous best upper bound: 0.09857010 (DeCorte, de Oliveira Filho,
Vallentin), giving chi >= 11.

## 기존 결과와 비교

| 상한 | 1/상한 | χ ≥ | 출처 |
|---|---|---|---|
| 0.1168 | 8.6 | 9 | 단순 LP (Oliveira–Vallentin 방식, 이 코드로 재현) |
| 0.09857010 | 10.1 | 11 | DeCorte–de Oliveira Filho–Vallentin (Davies 2026 표 1에서도 그대로) |
| 0.085026240 | 11.8 | 12 | 이 방식, 반지름 5개, K = 12, L = 16 (이전 버전) |
| 0.073575332 | 13.6 | 14 | 이 방식, 반지름 11개, K = 14, L = 24 (이전 버전) |
| **0.070738457** | **14.1** | **15** | 이 방식, 반지름 16개, K = 20, L = 24 (이 버전) |

## 방법

ℝ³에서 쓴 단일 앵커 완화(RO-BURa, m1-r3 시리즈; 착안은 K. T. Wong, arXiv:2612.19123의 앵커 구면 블록)를 S³ 위로 옮겼다.

정규화: δ = 밀도, F(d) = 거리 d인 두 점이 모두 집합에 있을 밀도, φ(d) = F(d)/δ = δ + ∫ Ω(td) dμ(t),
Ω(x) = 2J₁(x)/x, μ ≥ 0, μ의 질량 = 1 − δ. 집합에 든 점(앵커)을 하나 고르고, 반지름 r_i, r_j인 구면 위 두 점이
사이각 코사인 c로 모두 집합에 있을 조건부 확률을 m_ij(c) = Σ_ℓ (ℓ+1)² M_ℓ[ij] P_ℓ(c)로 쓴다.
덧셈 정리 Ω(t|r_i u − r_j v|) = Σ_ℓ (ℓ+1)² w_ℓ(r_i t) w_ℓ(r_j t) P_ℓ(c).

제약 (`build4.py`):
- 단위거리 회피: F(1) = 0, F′(1) = 0 (∫ J₂ dμ = 0). 구면 위 두 점이 거리 1이면 m = 0 (chord).
- 격자 위에서 0 ≤ φ ≤ 1.
- 대각: m_ii(1) = φ(r_i). 같은 삼각형을 다른 꼭짓점에서 본 값이 같음 (reroot).
- Boolean 부등식 m ≤ φ(d), m ≥ 0, m ≤ φ(r_i), m ≤ φ(r_j), m ≥ φ(r_i) + φ(r_j) − 1을 차수 K Bernstein 다항식과
  가중치 √(1−c²)로 적분해서 건다 (직교성 때문에 ℓ ≤ K 계수만 정확히 들어감).
- 양의 준정부호: 각 ℓ에서 M_ℓ ⪰ 0 (ℓ = 0은 테두리 [1, φ(r_i)] 포함), 다리 행렬 B_ℓ(μ) − M_ℓ ⪰ 0 (반지름 1 포함, ℓ = 0은 δ 포함).
- ℓ > L 부분은 띠별 오차 변수 |e_b| ≤ ρ_b(c)(s_bi + s_bj)/2, ρ_b ≥ 1/((lo+1) sin θ)로 엄밀히 처리.

각 제약의 근거: 모든 양은 주기 집합 A에 대한 평균 E_x[1_A(x)1_A(x+p)1_A(x+q)] 같은 Gram 핵에서 나오고,
회전 평균을 거쳐 구면 조화 전개 계수의 양의 준정부호성이 된다. F′(1) = 0은 F ≥ 0, F(1) = 0에서, 점 값은
Mercer 전개(Σ h_ℓ M_ℓ[ii] = φ(r_i)로 절대 수렴)에서, 다리 행렬은 가중치 1 − 1_A의 Gram 핵에서 나온다.

검증기는 승수 y_eq, y_le ≥ 0, Z ⪰ 0(정확한 유리수로 확인)에 대해
C0 + Σ G_v x_v + ∫ g dμ ≤ 0을 정확히 합산하고, 모든 t > 0에서 g(t) ≥ −η임을 확인한 뒤
δ ≤ (−C0 + Σ|G_v| B_v + η) / G_δ를 낸다 (|φ|, |M|, s ≤ 1, |e_b| ≤ ρ_b).

- `verify4.py`: g(t) ≥ −η를 [0, T]에서 정확한 유리수 끝점의 구간으로 덮어 각 구간에서 중점 값·도함수(공 산술)와
  |g″| 상계로 확인, t ≥ T는 Landau 부등식 |J_ν(x)| ≤ 0.7858 x^(−1/3)으로 처리.
- `indep/verify_indep.py`: `build4.py`와 `verify4.py`를 쓰지 않고 각 제약을 인증서의 태그와 점 목록에서 다시 만든다
  (chord는 거리가 정확히 1인지, reroot는 같은 삼각형인지 확인). 커널은 [0, 2]에서 정확한 유리수 Taylor 급수,
  [2, T]에서 폭 1/2 조각별 13차 Taylor 다항식(공 산술)과 나머지 항 상계, t ≥ T는 Landau 부등식.

## 검증

필요: Python 3, numpy, python-flint.

```
python3 verify4.py cert.json              # 약 14분 (프로세스 4개)
python3 indep/verify_indep.py cert.json   # 약 1~2분
```

마지막 줄: `RESULT: ... upper density <= 0.070738457` / `<= 0.070738456` (마지막 자리 반올림 차이).
실행 결과는 `verify_output.txt`, `indep/verify_output.txt`.

추가 점검 (`checks/`, 반지름 5개 인증서 기준으로 작성됨):
- `recheck_lagrangian.py`: 별도 코드로 정확 재합산.
- `check_formulas.py`: Bernstein 계수, 덧셈 정리, F′(1) 식, 띠 상계, Landau 상수, 도함수 상계를 수치로 대조.
- `ballset_test.py`: 4차원 공 하나(반지름 0.45, 0.7, 1.2)에 대해 모든 양을 따로 계산해 코드의 제약에 대입. 모두 성립 (`ball_*.txt`).
- `delta_atom_check.py`: δ가 모든 제약에 μ의 t = 0 원자로 일관되게 들어가는지 확인.

## 파일

| 파일 | 내용 |
|---|---|
| `verify4.py` | 검증기 |
| `build4.py` | 완화 문제의 제약을 정확한 산술로 만드는 코드 (`verify4.py`와 탐색이 같이 씀) |
| `indep/verify_indep.py` | 처음부터 따로 짠 두 번째 검증기 |
| `cert.json` | 승수 (정수/10¹⁵), 점 목록, 제약 태그. K = 20, L = 24, η = 2×10⁻⁵ |
| `search/` | 승수를 찾은 코드 (증명에는 쓰이지 않음): `search4.py` (원문제, cvxpy + Clarabel), `mkcert4.py` (반올림), `loop4.sh` |
| `checks/` | 위의 추가 점검 스크립트와 출력 |

반지름: 1/8 147/1000 1/5 67/250 321/1000 413/1000 47/100 27/50 333/500 731/1000 4/5 9/10 49/50 521/500 6/5 7/5.
재현: `K=20 L=24 TFINE=40 TFAR=3000 NFAR=300 EPS=1e-9 bash search/loop4.sh r16 2e-5 <반지름 16개>` (풀이 1회 약 47분, 메모리 약 7 GB)
(첫 풀이에서 커널이 내려간 t 지점을 격자에 더한 두 번째 풀이가 이 인증서).

## 한계와 주의

- 수학자 검토 없음. 기존 상한보다 크게 낮은 값이라 독립적인 재검토가 특히 필요하다.
- 꼬리 처리에 Landau(2000)의 상수 c = 0.7857468704…를 인용한다 (수치로도 ν = 0에서 최대 0.78574687 확인).
- χ(ℝ⁴) ≥ 15는 Davies의 정리(χ = χ_m in ℝ⁴, 2026-10 예비 원고)에 기댄다. 가측 색칠수 χ_m(ℝ⁴) ≥ 15는 이 인증서만으로 나온다.

## 인용

- Davies, Measurable obstructions for unmeasurable colourings, arXiv:2610.12301.
- E. DeCorte, F. M. de Oliveira Filho, F. Vallentin, Complete positivity and distance-avoiding sets, Math. Program. (2022), arXiv:1804.09099.
- F. M. de Oliveira Filho, F. Vallentin, JEMS 12 (2010).
- K. T. Wong, arXiv:2612.19123.
- L. Landau, Bessel functions: monotonicity and bounds, J. London Math. Soc. 61 (2000).
- RO-BURa, m1-r3-below-one-seventh, m1-r3-combined-certificate.
