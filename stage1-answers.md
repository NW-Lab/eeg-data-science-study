# 脳波データサイエンス入門テキスト ― 第1段階 練習問題 解答例

対象テキスト：[eeg-stage1-textbook.md](eeg-stage1-textbook.md) 第4章 練習問題（全6問）

数値はすべて被験者1の公開データ（PhysioNet EEG Motor Movement/Imagery Dataset）で実際に実行して得た実測値です（MNE-Python 1.13.2、Python 3.12で検証）。被験者やMNEのバージョンが変わると数値は多少変わりますが、傾向（大小関係・桁）は同じはずです。

## 前提セル

最初にこのセルを実行してください（テキスト2.4節と同じ内容に、matplotlibの日本語フォント設定を加えたものです）。ライブラリが足りない場合は `uv pip install mne numpy scipy matplotlib scikit-learn` で追加してください（`pip` ではなく `uv pip` です）。

```python
import numpy as np
import matplotlib.pyplot as plt
import mne
from mne.channels import make_standard_montage
from mne.datasets import eegbci

plt.rcParams["font.family"] = "Hiragino Sans"  # Macの場合。Windowsでは "Yu Gothic" に変える

def load_run(run, subject=1):
    fname = eegbci.load_data(subject, [run])[0]  # 被験者1
    raw = mne.io.read_raw_edf(fname, preload=True)
    eegbci.standardize(raw)  # チャンネル名を標準表記にそろえる
    raw.set_montage(make_standard_montage("spherical_1005"))
    return raw

raw_open = load_run(1)    # 開眼安静
raw_closed = load_run(2)  # 閉眼安静
raw_eeg = raw_closed      # テキストと同じく、主に閉眼データで練習する
```

初回実行時に保存先の確認（`Do you want to set the path: ... [y]/n?`）が出たら `y` と入力してEnterを押してください。

---

## 問1

**問題**：開眼（run 1）と閉眼（run 2）のデータを読み込み、チャンネル数とサンプリング周波数を確認せよ。

```python
for label, raw in [("開眼 run1", raw_open), ("閉眼 run2", raw_closed)]:
    print(label, "チャンネル数:", len(raw.ch_names),
          "サンプリング周波数:", raw.info["sfreq"], "Hz")
```

**期待される結果（実測）**：

```text
開眼 run1 チャンネル数: 64 サンプリング周波数: 160.0 Hz
閉眼 run2 チャンネル数: 64 サンプリング周波数: 160.0 Hz
```

**解説**：どちらも64チャンネル、160Hz（1秒間に160点）です。サンプリング周波数の半分である80Hzが測れる周波数の上限（ナイキスト周波数）で、第2段階の問3で効いてきます。チャンネル名は `raw_eeg.ch_names` で確認でき、Fp1、Cz、O1などの標準名になっています。

---

## 問2

**問題**：Fp1チャンネルの波形だけを表示し、まばたきと思われる波形を探せ。そのときの振幅はおよそ何マイクロボルトか。

```python
raw_eeg.copy().pick(["Fp1"]).plot(duration=20, scalings=dict(eeg=200e-6));
```

このデータは振幅が大きいので、既定より広いスケール（`scalings=dict(eeg=200e-6)`、200マイクロボルトを1目盛り）で表示します。0〜20秒を表示すると、約9秒のところに大きな山型の波が見えます。数値でも確認します。

```python
fp1 = raw_eeg.copy().pick(["Fp1"]).get_data()[0] * 1e6  # ボルト→マイクロボルト
fp1_filt = raw_eeg.copy().pick(["Fp1"]).filter(1, 40).get_data()[0] * 1e6
print("Fp1 最大値(uV):", fp1.max(), "その時刻(秒):", fp1.argmax() / raw_eeg.info["sfreq"])
print("Fp1 最小値(uV):", fp1.min())
print("1-40Hzフィルタ後 最大値(uV):", fp1_filt.max(),
      "その時刻(秒):", fp1_filt.argmax() / raw_eeg.info["sfreq"])
```

**期待される結果（実測）**：

```text
Fp1 最大値(uV): 256.0 その時刻(秒): 38.7
Fp1 最小値(uV): -238.0
1-40Hzフィルタ後 最大値(uV): 208.3 その時刻(秒): 8.94
```

![図1：閉眼Fp1の波形と、約9秒のまばたきと思われる山](eeg-answers-figures-stage1/fig1-blink-fp1.svg)

**解説**：まばたきと思われる大きな山は複数あり、約9.0秒の山は生波形で約232マイクロボルト、ゆっくりしたドリフトを除いた1〜40Hzフィルタ後でも約208マイクロボルトあります。記録全体の最大値は38.7秒の256マイクロボルトで、これも同種の大きな山です。つまりこの被験者のFp1では、まばたき級の波の振幅は**およそ200マイクロボルト前後**で、ヒントの「50マイクロボルトを超えることが多い」を大きく上回ります。脳波そのもの（標準偏差で数十マイクロボルト）より桁違いに大きいのが、まばたきアーティファクトの特徴です。

なお、開眼データ（run 1）のFp1はさらに大きく、最大値は9.675秒で597マイクロボルトでした。目を開けている方がまばたき・眼球運動の影響が強く出ます。

注意点として、生波形の最大値にはドリフト（ベースラインのゆっくりしたずれ）も含まれるため、「まばたきそのものの振幅」としてはフィルタ後の値の方が実態に近くなります。

---

## 問3

**問題**：O1（後頭部）とFp1（額）の波形を比べ、どちらがなめらか（低周波成分が強い）か述べよ。

```python
raw_eeg.copy().pick(["O1", "Fp1"]).plot(duration=10, scalings=dict(eeg=200e-6));
```

数値でも比べます。α帯域（8〜13Hz）だけを残したときの標準偏差が、元の標準偏差の何割になるかを見ると、「そのチャンネルの波形がどれだけα波でできているか」が分かります。

```python
for ch in ["O1", "Fp1"]:
    x = raw_eeg.copy().pick([ch]).get_data()[0] * 1e6
    xa = raw_eeg.copy().pick([ch]).filter(8, 13).get_data()[0] * 1e6
    print(ch, "標準偏差(uV):", round(float(x.std()), 1),
          "α帯域のみ標準偏差(uV):", round(float(xa.std()), 1),
          "比:", round(float(xa.std() / x.std()), 2))
```

**期待される結果（実測）**：

```text
O1 標準偏差(uV): 78.5 α帯域のみ標準偏差(uV): 61.7 比: 0.79
Fp1 標準偏差(uV): 70.7 α帯域のみ標準偏差(uV): 20.0 比: 0.28
```

**解説**：波形の見た目では、**O1の方がなめらかで規則的**です。閉眼時のO1は約0.1秒周期（約10Hz）のα波が支配的で、α帯域だけでも元の標準偏差の約8割（0.79）が残ります。一方Fp1は、まばたきやドリフトによる不規則な大きなうねりが中心で、α帯域の割合は約3割（0.28）しかありません。

ただし「低周波成分が強い」という言い方には注意が必要です。パワーの重心周波数（1〜40HzのPSDで重み付けした平均周波数）を計算すると、O1が約9.9Hz、Fp1が約6.1Hzで、**成分の中心が低いのはむしろFp1**です。Fp1のうねりはまばたき・ドリフトという「遅くて不規則な」成分、O1の波はα波という「10Hzで規則的な」成分、という違いです。「なめらか＝規則的」という意味ではO1、「低周波成分の割合が大きい」という意味ではFp1、と分けて答えるのが正確です。

---

## 問4

**問題**：開眼と閉眼でO1/O2の波形（またはPSD）を比べ、α波（8〜13Hz）がどちらで強いか述べよ。

```python
raw_open.copy().pick(["O1", "O2"]).compute_psd(fmin=1, fmax=40).plot();
raw_closed.copy().pick(["O1", "O2"]).compute_psd(fmin=1, fmax=40).plot();
```

帯域パワーを数値にすると、差がはっきりします。

```python
def band_power(raw, chs, fmin, fmax):
    psd = raw.copy().pick(chs).compute_psd(fmin=fmin, fmax=fmax)
    return psd.get_data().mean()  # チャンネル・周波数で平均

alpha_open = band_power(raw_open, ["O1", "O2"], 8, 13)
alpha_closed = band_power(raw_closed, ["O1", "O2"], 8, 13)
print("開眼 αパワー:", alpha_open)
print("閉眼 αパワー:", alpha_closed)
print("比（閉眼/開眼）:", alpha_closed / alpha_open)
```

**期待される結果（実測）**：

```text
開眼 αパワー: 4.42e-11
閉眼 αパワー: 6.29e-10
比（閉眼/開眼）: 14.2
```

（単位は V²/Hz。表示桁は環境により多少異なります。）

![図2：O1/O2平均PSDの開眼・閉眼比較](eeg-answers-figures-stage1/fig2-psd-alpha.svg)

**解説**：**閉眼の方が圧倒的に強く、α帯域パワーは約14倍**です。PSDでは、閉眼のときだけ8〜13Hz付近に山が立ち、ピークは約10Hzに出ます（閉眼PSDのピーク値約4.0×10⁻⁹ V²/Hz）。開眼ではその山がほぼ消えています。これがテキスト1.4節で説明したα波の抑制（alpha blocking）で、目を開けて視覚入力が入ると視覚野の同期リズムが崩れる現象です。波形表示でも、閉眼のO1/O2の方が振幅が大きく規則的に見えますが、数値化すると14倍という差が一目瞭然になります。

---

## 問5

**問題**：フィルタ（1〜40Hz）前後で波形を比べ、どう変わったか説明せよ。

```python
raw_filt = raw_closed.copy().filter(l_freq=1, h_freq=40)
raw_closed.copy().pick(["O1", "O2"]).plot(duration=10, scalings=dict(eeg=200e-6));  # フィルタ前
raw_filt.copy().pick(["O1", "O2"]).plot(duration=10, scalings=dict(eeg=200e-6));    # フィルタ後

for chs in [["O1"], ["O1", "O2"], ["Fp1"]]:
    before = raw_closed.copy().pick(chs).get_data().std() * 1e6
    after = raw_filt.copy().pick(chs).get_data().std() * 1e6
    print(chs, round(float(before), 1), "->", round(float(after), 1),
          f"({(after / before - 1) * 100:.1f}%)")
```

**期待される結果（実測、標準偏差マイクロボルト）**：

```text
['O1'] 78.5 -> 74.8 (-4.8%)
['O1', 'O2'] 79.2 -> 74.8 (-5.6%)
['Fp1'] 70.7 -> 50.6 (-28.4%)
```

![図3：1〜40Hzフィルタ前後の波形（O1とFp1、閉眼20〜30秒）](eeg-answers-figures-stage1/fig3-filter-before-after.svg)

**解説**：1〜40Hzフィルタで消えるのは、1Hz未満のゆっくりしたドリフトと、40Hzを超える細かいギザギザ（高周波ノイズ）です。ただし変化の大きさはチャンネルで大きく違います。

- **O1（後頭部）**：標準偏差は78.5→74.8マイクロボルト（−4.8%）と少ししか減りません。閉眼O1の振幅の大半はα波（8〜13Hz）で、1〜40Hzの範囲にすっぽり入るため、波形の見た目もほとんど変わりません。これは正常です。
- **Fp1（額）**：70.7→50.6マイクロボルト（−28.4%）と大きく減ります。Fp1にはドリフトやまばたき由来の低周波成分が多く含まれていて、その分が1Hzハイパスで落ちるためです。図3下段でも、ベースラインの大きなうねりがフィルタ後に小さくなっているのが分かります。

つまり1〜40Hzは、この演習で見たいα帯域（8〜13Hz）を残すための控えめなフィルタです。ただし1Hz未満と40Hz超の本物の脳波（δ帯域やγ帯域の一部）も一緒に弱められ、帯域内のアーティファクトは残ります。δ波やγ波を解析する場合は、この範囲をそのまま使わないでください。α波が支配的なチャンネルでは見た目がほぼ変わらず、ドリフトの多いチャンネルで効果が見えます。全64チャンネルの標準偏差では54.3→46.8マイクロボルトでした。

---

## 問6

**問題**：データ配列の形状から、記録時間（秒）を計算せよ。

```python
data = raw_eeg.get_data()   # 形状: (チャンネル数, 時間点数)
print(data.shape)
print("記録時間（秒）:", data.shape[1] / raw_eeg.info["sfreq"])
```

**期待される結果（実測）**：

```text
(64, 9760)
記録時間（秒）: 61.0
```

**解説**：配列は（64チャンネル、9760時間点）で、サンプリング周波数160Hzで割ると9760 ÷ 160 ＝ **61.0秒**です。開眼データも同じ形状・同じ長さです。「時間点数 ÷ サンプリング周波数 ＝ 記録時間」は、エポック切り出しや特徴量計算で繰り返し使う基本計算です。
