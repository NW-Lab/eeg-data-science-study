# 脳波データサイエンス入門テキスト ― 第3段階

## 公開データで分類モデルを作る

作成日：2026-12-27
対象：第2段階を終えた人（フィルタ、PSD、帯域パワーが計算できる）。機械学習の基礎（交差検証、ロジスティック回帰など）を知っている人。
到達目標：帯域パワーを特徴量にした分類モデルを作り、**被験者を分けた交差検証**で根拠のある精度を報告できるようになる。

このテキストのコードは、PhysioNet公開データの被験者1〜10で実際に実行して動作を確認しています（2026-12-27検証、相対パワーの定義を2026-12-28に修正して再検証）。精度の数値もその実行結果です。

---

## 第1章 課題設定 ― 何を分類するのか

### 1.1 まずは開眼／閉眼分類から

最終目標は「普通／少し異常」のような状態判定ですが、いきなり臨床データは入手も評価も難しい。そこで第3段階では、答えがはっきりしていて生理学的にも裏付けのある**開眼安静 vs 閉眼安静**を分類課題にします。閉眼で後頭部α波が増える現象（第1段階）を、モデルが拾えるかを見るわけです。

この課題は簡単そうに見えて、脳波分類の本質的な難しさを含んでいます。

- **個人差が大きい**：α波の強さやピーク周波数は人によって違う。ある人で効く特徴量が、別の人では効かないことがある
- **同じ人のデータは似ている**：同一被験者の切り取った区間同士は、電極の状態や頭の形まで共有している。評価を間違えると精度が水増しされる（第4章）

### 1.2 データの作り方

被験者1〜10の開眼（run 1）・閉眼（run 2）を使います。各60秒の記録を2秒ごとのエポックに切り、1エポック＝1サンプルとします。10人×2条件×30エポック＝600サンプルです。

初回は被験者2〜10のデータもダウンロードされます（1ファイル約1.3MB、合計約26MB）。

---

## 第2章 特徴量設計

### 2.1 帯域パワー特徴量

第2段階で計算した帯域パワーを、チャンネル×帯域の組み合わせで並べます。チャンネルは代表的な10個、帯域はδ・θ・α・βの4つで、40次元の特徴量になります。

ポイントは**対数を取る**ことです。パワーは桁で変動し、分布が大きく歪んでいます。対数を取ると分布が正規分布に近づき、ロジスティック回帰のような線形モデルが扱いやすくなります。「倍率の違い」を「差の違い」に変える変換だと思ってください。

もう1つ大事な区別があります。PSDの値は「1Hzあたりのパワー」で、単位は V²/Hz です。帯域の中で平均した**平均PSD**（V²/Hz）と、帯域全体のパワーである**帯域パワー**（V²）は別の量で、関係は次の通りです。

```text
帯域パワー (V²) ≒ 平均PSD (V²/Hz) × 帯域幅 (Hz)   ← 周波数方向の積分の近似
```

帯域幅はδが3Hz、θが4Hz、αが5Hz、βが17Hzと大きく違うため、平均PSDのまま帯域同士を足したり割ったりすると、「全体の中でαが何割か」という割合にはなりません。例えばPSDが全周波数で平坦でも、平均PSD同士を正規化すると4帯域とも1/4になってしまいます。**相対パワー（割合）を計算するときは、必ず帯域幅を掛けて積分した帯域パワー同士で割ってください。** 本テキストのコードでは、特徴量をこの積分した帯域パワーで統一します。なお、対数を取って標準化する絶対パワー特徴量では、帯域幅の定数倍は定数の足し算になって消えるため、平均PSDで計算しても精度は変わりません。違いが出るのは相対パワーや帯域間の割合を見るときです。

他に使われる特徴量も知っておきましょう。

| 特徴量 | 内容 | 向く場面 |
|---|---|---|
| 帯域パワー（対数） | 本テキストの基本 | 状態判定全般 |
| 帯域パワー比 | 例：α/β比、θ/β比 | 個人差の正規化、眠気・注意の指標 |
| 相対パワー | 積分した帯域パワーを4帯域合計で割る | 振幅の個人差を消したいとき |
| 時間領域統計量 | 標準偏差、最大値、ゼロ交差数など | アーティファクト検出、簡易判定 |
| 共分散行列＋リーマン幾何 | チャンネル間の相関構造そのもの | 運動イメージBCIの定番（発展） |

### 2.2 コード

```python
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"  # Mac標準の日本語フォント（Windowsなら "Yu Gothic"）
plt.rcParams["axes.unicode_minus"] = False
import mne
from mne.channels import make_standard_montage
from mne.datasets import eegbci

CH = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}

def load_run(subject, run):
    fname = eegbci.load_data(subject, [run])[0]
    raw = mne.io.read_raw_edf(fname, preload=True)
    eegbci.standardize(raw)
    raw.set_montage(make_standard_montage("spherical_1005"))
    return raw

def extract_features(subject, run):
    raw = load_run(subject, run).filter(1, 40).pick(CH)
    epochs = mne.make_fixed_length_epochs(raw, duration=2, preload=True)
    # エポックの既定multitaperは normalization="length" でsfreqで割らず、値が160倍になる。
    # 単位を V²/Hz として正しくするため normalization="full" を明示する
    psd = epochs.compute_psd(fmin=1, fmax=40, method="multitaper", normalization="full")
    freqs, power = psd.freqs, psd.get_data()  # (エポック, チャンネル, 周波数)
    feats = []
    for lo, hi in BANDS.values():
        mask = (freqs >= lo) & (freqs < hi)
        # 平均PSD (V²/Hz) × 帯域幅 (Hz) = 帯域パワー (V²)。相対パワーの計算に必須
        band_power = power[:, :, mask].mean(axis=2) * (hi - lo)
        feats.append(np.log10(band_power + 1e-20))
    return np.concatenate(feats, axis=1)  # (エポック, 40)

X, y, groups = [], [], []
for subject in range(1, 11):
    for run, label in [(1, 0), (2, 1)]:  # 0=開眼, 1=閉眼
        feats = extract_features(subject, run)
        X.append(feats)
        y += [label] * len(feats)
        groups += [subject] * len(feats)  # 被験者ID（評価で使う）
X, y, groups = np.vstack(X), np.array(y), np.array(groups)
print(X.shape, y.mean())  # (600, 40) 0.5
```

`groups`（被験者ID）を一緒に保持するのが、このテキストで一番大事な習慣です。理由は第4章で分かります。

---

## 第3章 ベースラインモデル

### 3.1 まず古典的MLから

いきなり深層学習に行かず、ロジスティック回帰とRandom Forestでベースラインを作ります。理由は、特徴量が40次元・600サンプルと小規模で、古典的MLが十分に戦える規模だからです。ベースラインの精度を知らないと、複雑なモデルの改善が本物かどうか判断できません。

### 3.2 被験者分割交差検証で評価する

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

models = {
    "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "rf": RandomForestClassifier(n_estimators=300, random_state=42),
}
for name, clf in models.items():
    scores = cross_val_score(clf, X, y, groups=groups, cv=GroupKFold(5))
    print(name, "精度 %.3f ± %.3f" % (scores.mean(), scores.std()))
```

検証結果：ロジスティック回帰 **0.695 ± 0.034**、Random Forest **0.697 ± 0.052**。偶然は0.5なので、学習はできていますが、思ったより高くありません。理由は第4章と第5章で考えます。

### 3.3 どの特徴量が効いているか

```python
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
clf.fit(X, y)
names = [f"{band}-{ch}" for band in BANDS for ch in CH]
coef = clf[-1].coef_[0]
order = np.argsort(np.abs(coef))[::-1][:12]
for i in order[:10]:
    print(names[i], round(coef[i], 2))

# 数値だけでなく図でも確認する（正＝閉眼方向、負＝開眼方向）
plt.figure(figsize=(8, 5))
colors = ["tab:red" if coef[i] > 0 else "tab:blue" for i in order]
plt.barh([names[i] for i in order][::-1], coef[order][::-1], color=colors[::-1])
plt.axvline(0, color="k", linewidth=0.8)
plt.xlabel("ロジスティック回帰の係数（正＝閉眼方向）")
plt.tight_layout(); plt.show()
```

![図1：効いている特徴量 上位12（全データで学習）](eeg-figures-stage3/fig1-coef.svg)

検証結果では、α-O1が正の係数（閉眼方向）で上位に来ており、生理学と合っています。一方でβ-Fp2の負の係数も大きく、これは閉眼で眼球運動や額の筋電が減ることを拾っている可能性があります。課題と無関係な手がかりを学んでいる疑いがある場合は、こうして係数を見て気づくことが大事です。**係数や重要度が生理学と合っているか確認する**のは、脳波MLの基本動作です。

### 3.4 混同行列で見る

```python
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix, classification_report

pred = cross_val_predict(clf, X, y, groups=groups, cv=GroupKFold(5))
cm = confusion_matrix(y, pred)
print(cm)
print(classification_report(y, pred, target_names=["開眼", "閉眼"]))

# 混同行列を図でも確認する
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks([0, 1], ["開眼と予測", "閉眼と予測"])
ax.set_yticks([0, 1], ["実際は開眼", "実際は閉眼"])
plt.tight_layout(); plt.show()
```

![図2：混同行列（被験者分割CV）](eeg-figures-stage3/fig2-confusion.svg)

検証では [[217, 83], [100, 200]]、精度0.695でした。開眼を閉眼と間違える／その逆がほぼ同数で、偏りはありません。

---

## 第4章 評価の罠 ― リークと被験者分割

### 4.1 ランダム分割すると精度が跳ね上がる

同じコードで、評価だけを通常のランダム分割に変えてみます。

```python
from sklearn.model_selection import StratifiedKFold

for name, clf in models.items():
    scores = cross_val_score(
        clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42))
    print(name, "ランダム分割 精度 %.3f ± %.3f" % (scores.mean(), scores.std()))
```

検証結果：ロジスティック回帰 **0.858**、Random Forest **0.915**。被験者分割の0.70から一気に跳ね上がります。

![図3：評価方法で精度はこれだけ変わる](eeg-figures-stage3/fig3-leakage.svg)

### 4.2 なぜ水増しされるのか

ランダム分割では、同じ被験者のエポックが訓練とテストの両方に入ります。モデルは「開眼／閉眼の違い」だけでなく、「この人の頭・電極・α波の癖」まで覚えてしまいます。テストのエポックは訓練で見た人そのものなので、当てやすいのです。

しかし実用場面では、判定したいのは**初めて見る人**の脳波です。だから評価も「訓練にいない人でテストする」形、つまり被験者分割（GroupKFold、Leave-One-Subject-Outなど）にしなければなりません。これを怠ると、論文やコンペで「精度92%」と報告しても、実用では70%しか出ない、ということが起きます。脳波MLで最も多い失敗です。

同じ種類のリークは他にもあります。

- **前処理のリーク**：全データで標準化やICAをfitしてから分割する。テストデータの情報が訓練に漏れる。対策は `Pipeline` の中に入れて、分割ごとにfitし直すこと
- **時間のリーク**：重なるエポック（overlap）をランダム分割する。隣り合うエポックはほぼ同じ信号
- **特徴量選択のリーク**：全データで「効く特徴量」を選んでから交差検証する

### 4.3 では0.70は悪いのか

被験者分割で0.70は、10人という少なさと、単純な帯域パワー特徴量を考えれば妥当な出発点です。改善の方向は次の通りです。

- 被験者数を増やす（このデータセットは109人分ある）
- 相対パワーや帯域比で個人差を正規化する
- αピーク周波数に合わせた個人別帯域を使う
- チャンネルを増やす、共分散特徴量を使う

大事なのは、改善を**被験者分割の精度**で測ることです。

---

## 第5章 深層学習（EEGNet）の位置づけ

脳波向けCNNの代表が **EEGNet** です。時間方向の畳み込み（周波数フィルタの学習に相当）と、空間方向の畳み込み（チャンネルの重み付け、ICAやCSPに相当）を分けた、小さなネットワークです。設計思想は「信号処理の知見をネットワーク構造に埋め込む」ことで、パラメータ数が少なく、小規模データでも学習しやすいのが特徴です。

ただし、本テキストではEEGNetのコードは載せません。理由は2つあります。

1. PyTorch等の追加環境が必要で、検証なしのコードを載せたくない
2. 600サンプル規模では、古典的MLのベースラインを大きく上回る保証がない

深層学習が効くのは、データが大量にある場合（Kaggle HMSのような大規模コンペ、第4段階）と、特徴量設計では拾えないパターンがある場合です。順序としては、古典的MLでベースラインと評価の枠組みを固めてから、同じ評価でEEGNetと比較するのが正しい進め方です。

他のデータセットにも触れておきます。**Sleep-EDF**（睡眠段階分類）は、状態判定に近く、ラベルが専門家判定で付けられた公開データです。**TUH EEG Corpus** は臨床脳波の大規模コーパスですが、利用には申請が必要です。「正常／異常」判定に進むなら、このあたりが候補になります。

---

## 第6章 練習問題

1. 被験者を20人に増やして、被験者分割精度がどう変わるか確認せよ。
2. 特徴量を相対パワー（積分した各帯域パワー÷4帯域合計）に変えて、精度を比べよ。平均PSDのまま正規化すると割合にならない点に注意すること。
3. チャンネルをO1/O2だけに絞ると精度はどうなるか。64チャンネル全部ではどうか。
4. Leave-One-Subject-Out（1人をテストに回す）で評価し、被験者ごとの精度のばらつきを見よ。精度が低い被験者はなぜか、PSDを見て考察せよ。
5. 運動イメージ（run 4, 8, 12）で左右分類を試みよ。特徴量はC3/C4のμ帯域（8〜13Hz）パワーを中心に設計せよ。
6. 標準化をPipelineの外（全データ）で行うリーク版と、正しい版で精度を比べよ。

### 解答のヒント

1. ダウンロードが増えるが、精度のばらつき（±）は小さくなるはず
2. 個人差の正規化になる。効くかどうかはデータ次第で、被験者分割で判断する
3. O1/O2だけでもαの情報はかなり残る。チャンネルを増やすと過学習との戦いになる
4. `LeaveOneGroupOut` を使う。αピークが弱い人は開閉眼差自体が小さい
5. 第2段階6.2節のERDが手がかり。試行数が少ないので精度は控えめに見る
6. 差は小さく見えることが多いが、原理として間違い。Pipelineに入れるのが正解

---

## 第7章 次の段階へ

第3段階で「正しく評価できる分類モデル」が作れるようになりました。第4段階では、Kaggleの過去コンペ（HMS等）を教材に、大規模データと上位解法の考え方を学びます。ここで身に付けた被験者分割の感覚は、コンペのリーク対策にもそのまま効きます。

### 参考資料

- PhysioNet EEG Motor Movement/Imagery Dataset：https://physionet.org/content/eegmmidb/1.0.0/
- scikit-learn 交差検証のドキュメント：https://scikit-learn.org/stable/modules/cross_validation.html
- EEGNet原論文（Lawhern et al., 2018）：https://arxiv.org/abs/1611.08024
