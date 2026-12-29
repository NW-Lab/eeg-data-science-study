# 脳波データサイエンス入門テキスト ― 第3段階 練習問題 解答例

## 公開データで分類モデルを作る

作成日：2026-12-27
対象テキスト：`eeg-stage3-textbook.md` 第6章 練習問題（全6問）

この解答例の数値は、実際にコードを実行して得た実測値です（2026-12-27検証、相対パワーの定義を2026-12-28に修正して問2・問4を再検証、Python 3.12 / MNE-Python 1.13.2 / scikit-learn 1.10.0、PhysioNet EEG Motor Movement/Imagery Dataset）。問1の被験者11〜20（S011〜S020）と問5の運動イメージ用run（4, 8, 12）もダウンロードして実行しています。評価はすべて被験者分割（GroupKFold 5分割、またはLeave-One-Subject-Out）で、偶然の精度は0.5です。

先に結論を表で示します（ロジスティック回帰、被験者分割CV）。

| 条件 | 精度（平均 ± fold間標準偏差） |
|---|---|
| 基準（10人、10ch×4帯域=40次元、対数パワー） | 0.695 ± 0.034 |
| 問1：20人に増やす | **0.760 ± 0.057** |
| 問2：相対パワー（対数）に変える（10人） | 0.728 ± 0.092 |
| 問3：O1/O2だけ（8次元） | **0.763 ± 0.108** |
| 問3：64チャンネル全部（256次元） | 0.668 ± 0.126 |
| 問4：Leave-One-Subject-Out（10人） | 平均0.695、被験者ごと0.50〜0.93 |
| 問5：運動イメージ左右分類（10人、被験者分割） | 0.600 ± 0.114 |
| 問6：標準化リーク版（10人） | 0.697（正しい版0.695、差は小さい） |

![図1：条件を変えたときの精度比較](eeg-answers-figures-stage3/fig1-accuracy-comparison.svg)

図1の誤差棒が大きい条件（問2・問3）があるのは、foldに入る被験者の組み合わせで精度が大きく揺れるためです。平均値だけでなくばらつきも一緒に見る、というのがこの段階の大事な習慣です。

---

## 前提セル（最初に1回実行）

Notebookで最初に実行するセルです。必要なライブラリが足りない場合は、先に次を実行してください。

```bash
uv pip install mne numpy scipy matplotlib scikit-learn
```

```python
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"  # Mac標準の日本語フォント（Windowsなら "Yu Gothic"）
plt.rcParams["axes.unicode_minus"] = False
import mne
from mne.channels import make_standard_montage
from mne.datasets import eegbci
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GroupKFold, StratifiedKFold,
                                     LeaveOneGroupOut, cross_val_score,
                                     cross_val_predict)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

CH = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}

def load_run(subject, run):
    fname = eegbci.load_data(subject, [run], update_path=True)[0]
    raw = mne.io.read_raw_edf(fname, preload=True)
    eegbci.standardize(raw)
    raw.set_montage(make_standard_montage("spherical_1005"))
    return raw

# テキスト2.2節の特徴量コードを、チャンネルと変換方法を変えられるよう拡張したもの
# エポックの compute_psd 既定（multitaper, normalization="length"）はsfreqで割らないため
# 値が160倍（sfreq=160Hz）になる。単位を V²/Hz として正しくするため normalization="full" を明示
# （channels=CH, mode="log" のときテキスト本文とまったく同じ）
def extract_features(subject, run, channels=CH, mode="log"):
    raw = load_run(subject, run).filter(1, 40).pick(channels)
    epochs = mne.make_fixed_length_epochs(raw, duration=2, preload=True)
    psd = epochs.compute_psd(fmin=1, fmax=40, method="multitaper", normalization="full")
    freqs, power = psd.freqs, psd.get_data()  # (エポック, チャンネル, 周波数)
    band_power = []
    for lo, hi in BANDS.values():
        mask = (freqs >= lo) & (freqs < hi)
        # 平均PSD (V²/Hz) × 帯域幅 (Hz) = 帯域パワー (V²)。相対パワーにはこの積分が必須
        band_power.append(power[:, :, mask].mean(axis=2) * (hi - lo))
    band_power = np.stack(band_power, axis=2)  # (エポック, チャンネル, 帯域)
    if mode == "log":                      # 対数パワー（テキスト本文）
        feats = np.log10(band_power + 1e-20)
    elif mode == "relative_log":           # 相対パワー（問2）＋対数
        feats = np.log10(band_power / band_power.sum(axis=2, keepdims=True) + 1e-20)
    elif mode == "relative":               # 相対パワーそのまま（問2の比較用）
        feats = band_power / band_power.sum(axis=2, keepdims=True)
    # 帯域→チャンネルの順に並べる（テキスト本文と同じ並び）
    return feats.transpose(0, 2, 1).reshape(len(feats), -1)

def build_dataset(subjects, channels=CH, mode="log"):
    X, y, groups = [], [], []
    for subject in subjects:
        for run, label in [(1, 0), (2, 1)]:  # 0=開眼, 1=閉眼
            feats = extract_features(subject, run, channels, mode)
            X.append(feats)
            y += [label] * len(feats)
            groups += [subject] * len(feats)
    return np.vstack(X), np.array(y), np.array(groups)

def evaluate(X, y, groups, label=""):
    models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "rf": RandomForestClassifier(n_estimators=300, random_state=42),
    }
    for name, clf in models.items():
        scores = cross_val_score(clf, X, y, groups=groups, cv=GroupKFold(5))
        print(f"{label} {name}: 精度 {scores.mean():.3f} ± {scores.std():.3f}  {np.round(scores, 3)}")
```

次に、テキスト本文と同じ基準データ（被験者1〜10）を作っておきます。以後の問はこれと比較します。

```python
X, y, groups = build_dataset(range(1, 11))
print(X.shape, y.mean())  # (600, 40) 0.5
evaluate(X, y, groups, "基準10人")
```

期待される結果（実測。テキスト3.2節の数値と一致します）:

```
(600, 40) 0.5
基準10人 logreg: 精度 0.695 ± 0.034  [0.7   0.725 0.733 0.642 0.675]
基準10人 rf: 精度 0.697 ± 0.052  [0.7   0.642 0.792 0.658 0.692]
```

---

## 問1

> 被験者を20人に増やして、被験者分割精度がどう変わるか確認せよ。

### コード

初回は被験者11〜20の開眼・閉眼データ（20ファイル、合計約26MB）がダウンロードされます。

```python
X20, y20, groups20 = build_dataset(range(1, 21))
print(X20.shape, y20.mean())  # (1200, 40) 0.5
evaluate(X20, y20, groups20, "問1 20人")
```

### 期待される結果（実測）

```
(1200, 40) 0.5
問1 20人 logreg: 精度 0.760 ± 0.057  [0.683 0.742 0.854 0.738 0.783]
問1 20人 rf: 精度 0.699 ± 0.031  [0.7   0.658 0.725 0.742 0.671]
```

### 解説

ロジスティック回帰は **0.695 → 0.760** とはっきり改善しました。訓練に入る被験者が増えることで、「特定の人の癖」ではなく「開眼／閉眼に共通する変化」を学べるようになったためと考えられます。被験者分割評価では、サンプル数（エポック数）よりも**被験者数**が効く、という好例です。

一方で注意点が2つあります。

- **ばらつきは必ずしも小さくなりません**。ロジスティック回帰のfold間標準偏差は0.034 → 0.057と、むしろ大きくなりました（Random Forestは0.052 → 0.031と小さくなっています）。foldの精度は「検証側にどの被験者が入ったか」で決まるため、難しい被験者が偏って入ったfoldは低くなります。被験者を増やすと平均は安定しますが、5分割のfold間標準偏差はそのままでは「評価の不確かさ」を表しきれません。問4のLOSOのように全被験者を順にテストに回す評価と併用すると、より確かな絵が見えます（参考：20人のLOSO精度はロジスティック回帰で0.758でした）。
- **Random Forestはほぼ横ばい**（0.697 → 0.699）でした。木モデルは40次元の特徴量のうち効くものを自分で選ぶため、被験者が増えても恩恵が小さい一方、線形モデルは全特徴量の重みを平均的に決めるので、被験者の多様性が直接効いた、と解釈できます。モデルによって「データの増やし方の効き方」が違うことも覚えておきましょう。

---

## 問2

> 特徴量を相対パワー（積分した各帯域パワー÷4帯域合計）に変えて、精度を比べよ。平均PSDのまま正規化すると割合にならない点に注意すること。

### コード

相対パワーはチャンネルごとに「その帯域のパワー ÷ 4帯域の合計」で計算します。ここでいう帯域パワーは、平均PSD（V²/Hz）に帯域幅（δ 3Hz、θ 4Hz、α 5Hz、β 17Hz）を掛けて周波数方向に積分した量（V²）です。平均PSDのまま正規化すると、帯域幅の違いを無視した「帯域平均PSDの正規化値」になり、平坦なPSDでも4帯域とも1/4になって「αが全体の何割か」を表せません。前提セルの `extract_features` は積分済みの帯域パワーを使うようになっているので、そのまま `mode` を切り替えるだけで正しい相対パワーになります。対数を取る版（`relative_log`）と取らない版（`relative`）の両方を試します。

```python
X_rel, y_rel, g_rel = build_dataset(range(1, 11), mode="relative_log")
evaluate(X_rel, y_rel, g_rel, "問2 相対パワー(log) 10人")

X_rel2, _, _ = build_dataset(range(1, 11), mode="relative")
evaluate(X_rel2, y_rel, g_rel, "問2 相対パワー(対数なし) 10人")

# 問1の20人でも確認する
X_rel20, y_rel20, g_rel20 = build_dataset(range(1, 21), mode="relative_log")
evaluate(X_rel20, y_rel20, g_rel20, "問2 相対パワー(log) 20人")
```

### 期待される結果（実測）

```
問2 相対パワー(log) 10人 logreg: 精度 0.728 ± 0.092  [0.6   0.883 0.75  0.7   0.708]
問2 相対パワー(log) 10人 rf: 精度 0.732 ± 0.069  [0.658 0.825 0.8   0.667 0.708]
問2 相対パワー(対数なし) 10人 logreg: 精度 0.703 ± 0.101  [0.558 0.867 0.742 0.658 0.692]
問2 相対パワー(対数なし) 10人 rf: 精度 0.732 ± 0.069  [0.658 0.825 0.8   0.667 0.708]
問2 相対パワー(log) 20人 logreg: 精度 0.787 ± 0.038  [0.767 0.783 0.858 0.746 0.779]
問2 相対パワー(log) 20人 rf: 精度 0.767 ± 0.034  [0.754 0.771 0.825 0.721 0.767]
```

### 解説

相対パワーは **効きました**。10人ではロジスティック回帰0.695 → 0.728、Random Forest 0.697 → 0.732。20人でも0.760 → 0.787、0.699 → 0.767と、両モデル・両人数で一貫して改善しています。対数の有無は、ロジスティック回帰では対数ありが0.728、なしが0.703と差があり、Random Forestでは同点（0.732）でした。

理由は個人差の正規化です。絶対パワーは、頭蓋骨の厚さや電極の接触などで人ごとに全体のレベルが大きく違います。モデルが絶対値を見ると、「この人の閉眼時のαパワー」が「別の人の開眼時のαパワー」と同じくらい、ということが起き、境界が引けません。相対パワーにすると全体のレベルが消え、「αが全体の中でどれだけの割合を占めるか」という、開閉眼で変わる部分だけが残ります。問4で見る「精度0.50の被験者」が相対パワーでは0.88まで回復するのも、同じ仕組みです。

ただし10人での改善（+0.03程度）は、fold間標準偏差（±0.09）の中に収まる大きさです。「10人の結果だけでは断定できないが、20人でも同じ方向に改善したので、効いている可能性が高い」という言い方が正確です。改善の主張には、被験者数を増やした確認やLOSOとの併用が効きます。

---

## 問3

> チャンネルをO1/O2だけに絞ると精度はどうなるか。64チャンネル全部ではどうか。

### コード

```python
X_o, y_o, g_o = build_dataset(range(1, 11), channels=["O1", "O2"])
print("O1/O2のみ:", X_o.shape)  # (600, 8)
evaluate(X_o, y_o, g_o, "問3 O1/O2のみ")

# 64チャンネル全部の名前を取得する
all_ch = load_run(1, 1).ch_names
print(len(all_ch), "チャンネル")
X_all, y_all, g_all = build_dataset(range(1, 11), channels=all_ch)
print("64ch全部:", X_all.shape)  # (600, 256)
evaluate(X_all, y_all, g_all, "問3 64ch全部")
```

### 期待される結果（実測）

```
O1/O2のみ: (600, 8)
問3 O1/O2のみ logreg: 精度 0.763 ± 0.108  [0.708 0.908 0.85  0.6   0.75 ]
問3 O1/O2のみ rf: 精度 0.718 ± 0.076  [0.717 0.783 0.775 0.575 0.742]
64 チャンネル
64ch全部: (600, 256)
問3 64ch全部 logreg: 精度 0.668 ± 0.126  [0.842 0.5   0.775 0.65  0.575]
問3 64ch全部 rf: 精度 0.722 ± 0.044  [0.7   0.692 0.808 0.708 0.7  ]
```

### 解説

結果は直感と逆で、**O1/O2だけ（8次元）が最も良く（0.763）、64チャンネル全部（256次元）はロジスティック回帰では基準より悪く（0.668）なりました**。

- **O1/O2だけが強い理由**：開眼／閉眼の差は後頭部α波に集中しています。関係ないチャンネル（額の筋電や眼球運動を拾うFp1/Fp2など）を入れると、モデルは訓練被験者にだけ通用する手がかりを学んでしまい、未知の被験者で外れます。生理学的に効く場所だけに絞ることは、それ自体が強力な正則化です。LOSOで見てもO1/O2のみは平均0.773と、40次元の0.695を上回りました。
- **64chが悪い理由**：256次元に対して訓練被験者は8人（5分割の訓練側）しかいません。次元が増えるほど、偶然の相関を拾う余地が増えます（次元の呪い）。foldごとの精度も0.50〜0.84と大きく揺れており、不安定さが見えます。Random Forestは特徴量を自分で選ぶため0.722と持ちこたえていますが、それでもO1/O2のみのロジスティック回帰には届きません。

「チャンネルを増やせば情報が増えて良くなる」とは限らず、**被験者数が少ないうちは、生理学の知識で特徴量を絞る方が強い**、というのがこの問の教訓です。逆に被験者が数百人規模になれば、64chの空間パターンを活かすモデル（共分散特徴量、EEGNetなど）が有利になる可能性があります。条件が変われば結論も変わるので、被験者分割精度で都度確認してください。

---

## 問4

> Leave-One-Subject-Out（1人をテストに回す）で評価し、被験者ごとの精度のばらつきを見よ。精度が低い被験者はなぜか、PSDを見て考察せよ。

### コード

```python
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
pred = cross_val_predict(clf, X, y, groups=groups, cv=LeaveOneGroupOut())
accs = [accuracy_score(y[groups == s], pred[groups == s]) for s in range(1, 11)]
for s, a in enumerate(accs, start=1):
    cm = confusion_matrix(y[groups == s], pred[groups == s])
    print(f"S{s:03d}: 精度 {a:.3f}  混同行列 {cm.tolist()}")
print(f"平均 {np.mean(accs):.3f} ± {np.std(accs):.3f}（被験者間）")

plt.figure(figsize=(9, 4.8))
colors = ["tab:red" if a < 0.6 else "tab:blue" for a in accs]
plt.bar([f"S{s:03d}" for s in range(1, 11)], accs, color=colors);
plt.axhline(0.5, color="k", ls="--", lw=1, label="偶然 (0.5)");
plt.axhline(np.mean(accs), color="tab:green", lw=1.5, label=f"平均 {np.mean(accs):.3f}");
plt.ylim(0, 1.05); plt.ylabel("精度"); plt.xlabel("テストに回した被験者")
plt.title("Leave-One-Subject-Out 精度（開眼 vs 閉眼）"); plt.legend(); plt.tight_layout();
```

### 期待される結果（実測）

```
S001: 精度 0.850  混同行列 [[23, 7], [2, 28]]
S002: 精度 0.717  混同行列 [[13, 17], [0, 30]]
S003: 精度 0.533  混同行列 [[2, 28], [0, 30]]
S004: 精度 0.900  混同行列 [[24, 6], [0, 30]]
S005: 精度 0.633  混同行列 [[30, 0], [22, 8]]
S006: 精度 0.517  混同行列 [[30, 0], [29, 1]]
S007: 精度 0.683  混同行列 [[11, 19], [0, 30]]
S008: 精度 0.683  混同行列 [[21, 9], [10, 20]]
S009: 精度 0.500  混同行列 [[30, 0], [30, 0]]
S010: 精度 0.933  混同行列 [[29, 1],  [3, 27]]
平均 0.695 ± 0.149（被験者間）
```

![図2：Leave-One-Subject-Out 被験者ごとの精度（問4）](eeg-answers-figures-stage3/fig2-loso-per-subject.svg)

### 解説：ばらつきの正体

平均0.695はGroupKFoldの結果と一致しますが、被験者ごとは **0.50〜0.93** と大きくばらつきます。混同行列を見ると、低い被験者には2つのパターンがあります。

- **全部を一方に予測してしまう型**：S009は全エポックを「開眼」と予測（精度0.50）、S006もほぼ全て「開眼」（0.52）、逆にS003はほぼ全て「閉眼」（0.53）。モデルがその人の開閉眼の差を見分けられていないのではなく、その人の特徴量全体が、訓練被験者で引いた境界の片側に寄ってしまっている状態です。
- **αの開閉眼差自体が小さい型**：後述のS006がこれに当たります。

次にPSDで確認します。O1/O2の平均PSDと、α帯域パワーの閉眼／開眼比を被験者ごとに出します。

```python
def psd_curve(subject, run, channels=["O1", "O2"]):
    raw = load_run(subject, run).filter(1, 40).pick(channels)
    epochs = mne.make_fixed_length_epochs(raw, duration=2, preload=True)
    psd = epochs.compute_psd(fmin=1, fmax=40, method="multitaper", normalization="full")
    return psd.freqs, psd.get_data().mean(axis=(0, 1))  # エポック・チャンネル平均

for s in range(1, 11):
    ratios = []
    for run in [1, 2]:
        freqs, curve = psd_curve(s, run)
        mask = (freqs >= 8) & (freqs < 13)
        ratios.append(curve[mask].mean())
    print(f"S{s:03d}: αパワー比 閉眼/開眼 = {ratios[1] / ratios[0]:.2f}")

# 最も低いS009と最も高いS010のPSDを並べる
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, s in zip(axes, [9, 10]):
    for run, label, color in [(1, "開眼", "tab:blue"), (2, "閉眼", "tab:red")]:
        freqs, curve = psd_curve(s, run)
        ax.semilogy(freqs, curve * 1e12, label=label, color=color);
    ax.axvspan(8, 13, color="orange", alpha=0.15, label="α帯域 8-13Hz");
    ax.set_title(f"S{s:03d}"); ax.set_xlabel("周波数 (Hz)"); ax.set_xlim(1, 40)
    ax.grid(alpha=0.3); ax.legend();
axes[0].set_ylabel("PSD (µV²/Hz)  O1/O2平均"); plt.tight_layout();

# 参考：波形そのものも確認できる（scalingsで振幅スケールを明示）
raw = load_run(9, 2).filter(1, 40).pick(["O1", "O2"])
raw.plot(duration=10, scalings=dict(eeg=50e-6), title="S009 閉眼 O1/O2");
```

実測のαパワー比（閉眼／開眼、O1/O2平均）は次の通りです。

| 被験者 | S001 | S002 | S003 | S004 | S005 | S006 | S007 | S008 | S009 | S010 |
|---|---|---|---|---|---|---|---|---|---|---|
| α比 | 13.30 | 9.54 | 16.21 | 25.45 | 1.41 | 1.10 | 3.18 | 6.37 | 3.35 | 9.91 |
| LOSO精度 | 0.85 | 0.72 | 0.53 | 0.90 | 0.63 | 0.52 | 0.68 | 0.68 | 0.50 | 0.93 |

![図3：精度が最も低い被験者（S009）と最も高い被験者（S010）のPSD（問4）](eeg-answers-figures-stage3/fig3-psd-low-high.svg)

### 解説：精度が低い被験者はなぜか

図3左のS009を見ると、閉眼でα帯域（8〜13Hz）のピークははっきり出ています（α比3.35）。「αが出ていない人」ではありません。それなのに精度は0.50で、全エポックが「開眼」と予測されました。一方S010（右）はα比9.91と差が大きく、精度0.93です。

ここから分かるのは、**精度の低さはα比の小ささだけでは説明できない**ということです。S003はα比16.21と全被験者で2番目に大きいのに精度0.53です。逆にα比1.41のS005は0.63あります。相関があるのはS006（α比1.10、精度0.52）のように「そもそも開閉眼差が小さい人」だけです。

主因は、特徴量が**絶対パワーの対数**であることです。人の全体的なパワーレベルには大きな個人差があるため、ある人の閉眼時の特徴量が、訓練被験者の開眼時の範囲に入ってしまう（S009型）、あるいは開眼時から訓練被験者の閉眼の範囲に入っている（S003型）ことが起きます。モデルは「その人の中でαが増えたか」ではなく「絶対値が境界を超えたか」で判定しているので、レベルのずれた人は丸ごと片側に倒れます。

この解釈は、対策で裏付けられます。

- **相対パワー（問2）に変えると**、S009のLOSO精度は0.50 → **0.88**、S003は0.53 → 0.67、全体の平均は0.695 → 0.723になりました。全体レベルを消すことで、境界のずれが解消されたわけです
- **O1/O2だけ（問3）に絞ると**、S009は0.85、S003は0.87、平均0.773になりました。レベルずれの影響を受ける無関係なチャンネルの特徴量が減ったためです
- ただしS006はどちらの対策でも0.50〜0.53のままでした。α比1.10と開閉眼差自体がほぼないため、特徴量の工夫では救えません。こういう被験者が一定数いること自体が、被験者分割精度の上限を決めています

「平均精度0.70」の中身は、0.93の人も0.50の人も混ざった平均です。被験者ごとの精度と混同行列、PSDをセットで見ることで、「モデルの問題か、特徴量の問題か、その人の信号の問題か」を切り分けられます。これが誤り分析の基本形です。

---

## 問5

> 運動イメージ（run 4, 8, 12）で左右分類を試みよ。特徴量はC3/C4のμ帯域（8〜13Hz）パワーを中心に設計せよ。

### 条件の明記

被験者は1〜10の10名に絞りました（初回はrun 4, 8, 12の30ファイルがダウンロードされます）。各runで左手／右手の運動イメージ試行が15回ずつあるので、合計450試行（左230・右220）です。アノテーションは T1=左手、T2=右手 で、試行開始から4秒間を1サンプルとします。評価は開閉眼分類と同じく被験者分割（GroupKFold 5分割）です。

生理学的な手がかりはERD（事象関連脱同期）です。右手をイメージすると左半球の運動野（C3付近）のμ帯域（8〜13Hz、αと同じ周波数帯ですが運動野のリズム）が弱まり、左手をイメージすると右半球（C4付近）が弱まります。つまり「C3とC4のどちらが弱まっているか」が左右の手がかりになります。

### コード

```python
MI_CH = ["C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4"]

def extract_mi(subject):
    X_list, y_list = [], []
    for run in [4, 8, 12]:
        raw = load_run(subject, run).filter(1, 40)
        events, event_id = mne.events_from_annotations(raw)
        epochs = mne.Epochs(raw, events,
                            event_id={k: v for k, v in event_id.items()
                                      if k in ("T1", "T2")},
                            tmin=0.0, tmax=4.0, baseline=None, preload=True)
        epochs = epochs.pick(MI_CH)
        psd = epochs.compute_psd(fmin=1, fmax=40, method="multitaper", normalization="full")
        freqs, power = psd.freqs, psd.get_data()
        def band_log_power(lo, hi):
            mask = (freqs >= lo) & (freqs < hi)
            return np.log10(power[:, :, mask].mean(axis=2) + 1e-20)
        mu = band_log_power(8, 13)     # μ帯域
        beta = band_log_power(13, 30)  # β帯域（運動後リバウンドも含む）
        feats = np.column_stack([
            mu[:, 0], mu[:, 1], mu[:, 0] - mu[:, 1],        # μ: C3, C4, 差
            beta[:, 0], beta[:, 1], beta[:, 0] - beta[:, 1],  # β: C3, C4, 差
            mu,                                              # μ: 7チャンネル全部
        ])
        labels = epochs.events[:, -1]
        y_list.append(np.array([0 if v == event_id["T1"] else 1 for v in labels]))
        X_list.append(feats)
    return np.vstack(X_list), np.concatenate(y_list)

X_mi, y_mi, g_mi = [], [], []
for s in range(1, 11):
    feats, labels = extract_mi(s)
    X_mi.append(feats); y_mi.append(labels); g_mi += [s] * len(labels)
X_mi, y_mi, g_mi = np.vstack(X_mi), np.concatenate(y_mi), np.array(g_mi)
print(X_mi.shape, np.bincount(y_mi))  # (450, 13) [230 220]  0=左手, 1=右手

subsets = {
    "μ C3/C4のみ": [0, 1],
    "μ C3/C4+差": [0, 1, 2],
    "μ+β C3/C4+差": list(range(6)),
    "μ 7ch全部": list(range(6, 13)),
    "全部13次元": list(range(13)),
}
for name, cols in subsets.items():
    evaluate(X_mi[:, cols], y_mi, g_mi, f"問5 {name}")
```

### 期待される結果（実測）

```
(450, 13) [230 220]
問5 μ C3/C4のみ logreg: 精度 0.580 ± 0.103  [0.6   0.6   0.4   0.722 0.578]
問5 μ C3/C4のみ rf: 精度 0.476 ± 0.031  [0.533 0.467 0.444 0.456 0.478]
問5 μ C3/C4+差 logreg: 精度 0.582 ± 0.104  [0.611 0.6   0.4   0.722 0.578]
問5 μ+β C3/C4+差 logreg: 精度 0.600 ± 0.114  [0.567 0.6   0.433 0.789 0.611]
問5 μ+β C3/C4+差 rf: 精度 0.560 ± 0.075  [0.522 0.611 0.433 0.644 0.589]
問5 μ 7ch全部 logreg: 精度 0.584 ± 0.103  [0.578 0.611 0.422 0.744 0.567]
問5 μ 7ch全部 rf: 精度 0.482 ± 0.051  [0.533 0.511 0.444 0.4   0.533]
問5 全部13次元 logreg: 精度 0.600 ± 0.089  [0.611 0.622 0.456 0.733 0.578]
問5 全部13次元 rf: 精度 0.520 ± 0.042  [0.522 0.511 0.444 0.489 0.533]
```

### 解説

被験者分割では、最も良い構成（μ+β＋左右差、または全部13次元）でもロジスティック回帰で **0.600** でした。開閉眼分類（0.70〜0.76）よりかなり難しい課題です。理由は3つあります。

1. **信号が弱い**：開閉眼のα変化は後頭部全体の大きな変化ですが、運動イメージのERDは運動野の局所的な弱まりで、しかも「イメージの上手さ」に個人差があります
2. **試行数が少ない**：1人あたり45試行しかなく、被験者分割では訓練が8人×45=360試行です
3. **個人差が大きい**：LOSOで見ると被験者ごとの精度は0.38〜0.87と大きくばらつき（平均0.609）、中には偶然以下（S003: 0.38）の人もいます。参考に、同じ人を訓練に含める被験者内CV（各被験者の中で5分割）では平均0.631でした。被験者分割との差は開閉眼ほど劇的ではありませんが、それでも「見たことのない人」への一般化が壁になっています

特徴量の比較では、C3−C4の差を明示的に入れること、β帯域を足すことが効きました（0.580 → 0.600）。左右差はERDの「どちらが弱まったか」を直接表す量で、全体レベルの個人差も相殺されます。問2の相対パワー、問4のレベルずれと同じ教訓がここでも効いています。Random Forestは全構成でロジスティック回帰以下でした。試行数が少なく、効く特徴量が「左右差」という単純な構造のときは、線形モデルが強いという例です。

発展として、運動イメージBCIの定番は共分散行列＋リーマン幾何（テキスト2.1節の表）やCSP（共通空間パターン）です。C3/C4の2点ではなく、チャンネル間の相関構造から「左右で最も差が出る空間フィルタ」を学習する方法で、被験者内では大きく精度が上がることが知られています。ただし被験者をまたぐ一般化は依然として難しく、実用BCIでは被験者ごとのキャリブレーション（その人のデータで少し学習し直す）が前提になっています。「精度0.60」を低いと切り捨てるのではなく、「被験者分割で0.60、被験者内で0.63、個人差は0.38〜0.87」と条件付きで報告できることが、この段階の到達点です。

---

## 問6

> 標準化をPipelineの外（全データ）で行うリーク版と、正しい版で精度を比べよ。

### コード

```python
# 正しい版：Pipelineの中で、分割ごとに訓練側だけで標準化をfitする
proper = cross_val_score(
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    X, y, groups=groups, cv=GroupKFold(5))
print(f"正しい版（被験者分割）: {proper.mean():.4f}")

# リーク版：全データで標準化してから分割する（テスト側の情報が訓練に漏れる）
X_leak = StandardScaler().fit_transform(X)
leak = cross_val_score(LogisticRegression(max_iter=1000),
                       X_leak, y, groups=groups, cv=GroupKFold(5))
print(f"リーク版（被験者分割）: {leak.mean():.4f}")

# ランダム分割でも比べてみる
proper_r = cross_val_score(
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42))
leak_r = cross_val_score(LogisticRegression(max_iter=1000),
                         X_leak, y, cv=StratifiedKFold(5, shuffle=True, random_state=42))
print(f"正しい版（ランダム分割）: {proper_r.mean():.4f}")
print(f"リーク版（ランダム分割）: {leak_r.mean():.4f}")
```

### 期待される結果（実測）

```
正しい版（被験者分割）: 0.6950
リーク版（被験者分割）: 0.6967
正しい版（ランダム分割）: 0.8583
リーク版（ランダム分割）: 0.8583
```

（20人でも確認済みで、正しい版0.7600に対してリーク版0.7608でした。）

### 解説

差は **+0.0017** と、ほとんど見えません。ランダム分割では小数第4位まで一致しました。これは「リークしてもよい」という意味ではなく、標準化のリークがこの条件では小さい、ということです。

理由を考えます。標準化で漏れるのは「全データの平均と標準偏差」だけです。600サンプルあれば、テスト側120サンプルを除いても平均・標準偏差はほとんど変わりません。しかもロジスティック回帰は、特徴量のスケールが少し変わっても係数を調整して吸収できます。漏れる情報量が少なく、モデルがそれに敏感でないため、精度への影響が小さいのです。

しかし原理としては間違いであり、条件次第で差は大きくなります。

- **サンプル数が少ないとき**：テスト側の占める割合が大きく、平均・標準偏差が大きくずれます
- **特徴量選択やICAなど、強い前処理を全データでfitしたとき**：「どの特徴量が効くか」を全データで選ぶリークは、標準化とは比べものにならないほど精度を水増しします。テキスト4.2節の「特徴量選択のリーク」がこれです
- **外れ値処理や正規化の統計量がラベルと相関するとき**：例えばクラスごとに分布が違う特徴量では、全データの平均自体がラベル情報を含みます

対処は簡単で、標準化を含む前処理はすべて `Pipeline` の中に入れ、分割ごとに訓練側だけでfitし直すことです。コストはほぼゼロで、リークの心配が原理的に消えます。「差が小さいから大丈夫」ではなく「差が出る条件を考えなくて済む書き方をする」のが正解です。なお、被験者分割とランダム分割の差（0.695 vs 0.858）の方が圧倒的に大きいことも、数字で確認できました。リーク対策の優先順位は、まず分割方法、次に前処理の置き場所です。

---

## まとめ：この段階で身につけること

- 被験者分割評価では、エポック数より被験者数が効く（問1：10人0.695 → 20人0.760）
- 相対パワーや左右差のような「全体レベルを消す」特徴量は、個人差に強い（問2・4・5）
- チャンネルは増やせば良いわけではない。生理学で絞った8次元が256次元に勝つことがある（問3）
- 平均精度の中身は被験者ごとに大きく違う。混同行列とPSDで「モデルの問題か、特徴量の問題か、信号の問題か」を切り分ける（問4）
- 運動イメージは開閉眼より難しい。条件付きで数字を報告する（問5）
- 前処理はPipelineの中へ。リークの差が見えなくても、原理的に正しい書き方をする（問6）
