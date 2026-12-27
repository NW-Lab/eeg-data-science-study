# 脳波データサイエンス入門テキスト ― 第2段階 練習問題 解答例

対象テキスト：[eeg-stage2-textbook.md](eeg-stage2-textbook.md) 第7章 練習問題（全6問）

数値はすべて被験者1の公開データ（PhysioNet EEG Motor Movement/Imagery Dataset）で実際に実行して得た実測値です（MNE-Python 1.13.2、Python 3.12で検証）。被験者やMNEのバージョンが変わると数値は多少変わりますが、傾向（大小関係・桁）は同じはずです。

## 前提セル

最初にこのセルを実行してください（テキスト第1章と同じ内容に、matplotlibの日本語フォント設定を加えたものです）。ライブラリが足りない場合は `uv pip install mne numpy scipy matplotlib scikit-learn` で追加してください（`pip` ではなく `uv pip` です）。

```python
import numpy as np
import matplotlib.pyplot as plt
import mne
from mne.channels import make_standard_montage
from mne.datasets import eegbci

plt.rcParams["font.family"] = "Hiragino Sans"  # Macの場合。Windowsでは "Yu Gothic" に変える

def load_run(run, subject=1):
    fname = eegbci.load_data(subject, [run])[0]
    raw = mne.io.read_raw_edf(fname, preload=True)
    eegbci.standardize(raw)
    raw.set_montage(make_standard_montage("spherical_1005"))
    return raw

raw_open = load_run(1)    # 開眼安静
raw_closed = load_run(2)  # 閉眼安静
print(raw_closed.info["sfreq"])  # サンプリング周波数 160.0 Hz
```

初回実行時に保存先の確認（`Do you want to set the path: ... [y]/n?`）が出たら `y` と入力してEnterを押してください。問5ではrun 8と12も使うため、初回のみ追加でダウンロードされます（1ファイル約2〜3MB）。

---

## 問1

**問題**：閉眼データに1〜40Hzフィルタをかけ、O1の標準偏差がフィルタ前後でどう変わるか数値で示せ。

```python
raw_filt = raw_closed.copy().filter(l_freq=1, h_freq=40)

before = raw_closed.copy().pick(["O1"]).get_data().std() * 1e6
after = raw_filt.copy().pick(["O1"]).get_data().std() * 1e6
print("フィルタ前 O1標準偏差(uV):", round(float(before), 1))
print("フィルタ後 O1標準偏差(uV):", round(float(after), 1))
print("変化率(%):", round(float((after / before - 1) * 100), 1))
```

**期待される結果（実測）**：

```text
フィルタ前 O1標準偏差(uV): 78.5
フィルタ後 O1標準偏差(uV): 74.8
変化率(%): -4.8
```

**解説**：O1の標準偏差は78.5→74.8マイクロボルトで、**約5%しか減りません**。閉眼O1の振幅の大半はα波（8〜13Hz）で、1〜40Hzの通過帯域の中にあるためです。減った約5%分が、1Hz未満のドリフトと40Hz超の高周波ノイズです。

内訳も確認できます。1Hzハイパスだけだと約74.9マイクロボルト、40Hzローパスだけだと約78.4マイクロボルトで、このデータのO1では減分のほぼ全部が低周波側（ドリフト）でした。逆に、ドリフトやまばたき成分の多いFp1では同じフィルタで70.7→50.6マイクロボルト（−28%）と大きく減ります。「フィルタの効き方はチャンネルの成分構成で決まる」ことが分かります。

---

## 問2

**問題**：開眼・閉眼それぞれについて、O1/O2のθ（4〜8Hz）、α（8〜13Hz）、β（13〜30Hz）帯域パワーを計算し、どの帯域で開閉眼差が最大か述べよ。

```python
def band_power(raw, chs, fmin, fmax):
    psd = raw.copy().pick(chs).compute_psd(fmin=fmin, fmax=fmax)
    return psd.get_data().mean()  # チャンネル・周波数で平均

bands = {"θ (4-8Hz)": (4, 8), "α (8-13Hz)": (8, 13), "β (13-30Hz)": (13, 30)}
for name, (fmin, fmax) in bands.items():
    p_open = band_power(raw_open, ["O1", "O2"], fmin, fmax)
    p_closed = band_power(raw_closed, ["O1", "O2"], fmin, fmax)
    print(name, "開眼:", f"{p_open:.2e}", "閉眼:", f"{p_closed:.2e}",
          "比（閉眼/開眼）:", round(float(p_closed / p_open), 2))
```

**期待される結果（実測、単位 V²/Hz）**：

| 帯域 | 開眼 | 閉眼 | 比（閉眼/開眼） |
|---|---|---|---|
| θ（4〜8Hz） | 5.76×10⁻¹¹ | 7.71×10⁻¹¹ | 1.34 |
| α（8〜13Hz） | 4.42×10⁻¹¹ | 6.29×10⁻¹⁰ | **14.21** |
| β（13〜30Hz） | 1.54×10⁻¹¹ | 3.92×10⁻¹¹ | 2.54 |

**解説**：開閉眼差が最大なのは**α帯域で約14倍**です。θは約1.3倍、βは約2.5倍と、閉眼でやや増えるものの桁が違います。閉眼で増えるのは主にα波であり、これが第3段階で「開眼／閉眼の分類」にαパワーが強い特徴量になる理由です。

注意点として、絶対値は被験者や電極の状態で大きく変わるため、実務では対数を取る、帯域比を取る、相対パワーにするなどの正規化をします（テキスト3.3節）。

---

## 問3

**問題**：PSDを80Hz近くまで描き、60Hz付近のピークを確認せよ。ノッチフィルタ後にピークが消えることも確認せよ。

サンプリング周波数160Hzのナイキスト周波数は80Hzなので、`fmax=79` まで描きます。60Hzのピークはチャンネルによって大きさが違うため、全64チャンネル平均で見ると確認しやすくなります。

```python
raw_notch = raw_closed.copy().notch_filter(freqs=[60])

fig, ax = plt.subplots(figsize=(9, 4.5))
for label, raw in [("ノッチ前", raw_closed), ("60Hzノッチ後", raw_notch)]:
    psd = raw.compute_psd(fmin=1, fmax=79)
    ax.semilogy(psd.freqs, psd.get_data().mean(axis=0), label=label)
ax.axvline(60, color="gray", linestyle="--")
ax.set_xlabel("周波数 (Hz)")
ax.set_ylabel("PSD (V²/Hz)（全64ch平均）")
ax.legend()
plt.show();
```

数値でも確認します。

```python
for label, raw in [("ノッチ前", raw_closed), ("ノッチ後", raw_notch)]:
    psd = raw.compute_psd(fmin=1, fmax=79)
    p = psd.get_data().mean(axis=0)  # 全チャンネル平均
    f = psd.freqs
    i60 = np.argmin(np.abs(f - 60))
    print(label, "60Hz PSD:", f"{p[i60]:.2e}",
          "55-57Hz平均:", f"{p[(f >= 55) & (f <= 57)].mean():.2e}",
          "63-65Hz平均:", f"{p[(f >= 63) & (f <= 65)].mean():.2e}")
```

**期待される結果（実測、全64チャンネル平均、単位 V²/Hz）**：

```text
ノッチ前 60Hz PSD: 1.79e-11 55-57Hz平均: 1.53e-12 63-65Hz平均: 7.04e-13
ノッチ後 60Hz PSD: 3.60e-16 55-57Hz平均: 1.53e-12 63-65Hz平均: 7.05e-13
```

![図1：閉眼データのPSD（1〜79Hz）と60Hzノッチの効果](eeg-answers-figures-stage2/fig1-notch-psd.svg)

**解説**：ノッチ前は、60Hzちょうどに周囲（55〜57Hz平均の約12倍、63〜65Hz平均の約25倍）の鋭いピークがあります。このデータは米国で記録されたため、電源周波数60Hzのノイズです。ノッチフィルタ後は60HzのPSDが3.6×10⁻¹⁶と実質ゼロになり、ピークが消えます。一方、55〜57Hzや63〜65Hzの平均はほぼ変わらず、ノッチが60Hz付近だけを削っていることが分かります。図1右の拡大図では、60Hzに深い谷ができているのも見えます。

ピークの大きさはチャンネルで違い、Fp1/Fp2平均では約4.7×10⁻¹¹と大きく、O1/O2平均では約2.3×10⁻¹²と小さい値でした。電源ノイズは電極のインピーダンスなどに依存するため、チャンネルごとに強さが変わります。

なお日本で記録する場合は、東日本50Hz／西日本60Hzに合わせてノッチをかけます。ただしノッチはその周波数の脳波成分（γ帯域）も一緒に消す点に注意してください（テキスト2.3節）。

---

## 問4

**問題**：ICAで成分を20個に分解し、地形図からまばたき成分を特定せよ。その成分を除去した前後でFp1の標準偏差を比べよ。

```python
raw_ica = raw_closed.copy().filter(1, 40)
ica = mne.preprocessing.ICA(n_components=20, rng=42, max_iter=500)
ica.fit(raw_ica)
ica.plot_components();
```

20成分の地形図が並びます。額（Fp1/Fp2付近）に強く集中している成分がまばたき成分です。この条件（`rng=42`）では**番号2の成分（IC2）**が該当します。裏付けとして、各成分の時間波形とFp1波形の相関も計算できます。

```python
sources = ica.get_sources(raw_ica).get_data()  # 形状: (成分, 時間点)
fp1 = raw_ica.copy().pick(["Fp1"]).get_data()[0]
corrs = [np.corrcoef(sources[i], fp1)[0, 1] for i in range(len(sources))]
print("Fp1との相関が最大の成分:", int(np.argmax(np.abs(corrs))),
      "相関係数:", round(float(corrs[int(np.argmax(np.abs(corrs)))]), 2))
```

**期待される結果（実測）**：相関が最大の成分は番号2で、相関係数は約0.75です（次点は0.30程度で、はっきり差があります）。

除去して前後を比べます。

```python
ica.exclude = [2]  # 自分の地形図で確認した番号に変える
raw_clean = ica.apply(raw_ica.copy())

for ch in ["Fp1", "O1"]:
    before = raw_ica.copy().pick([ch]).get_data().std() * 1e6
    after = raw_clean.copy().pick([ch]).get_data().std() * 1e6
    print(ch, round(float(before), 1), "->", round(float(after), 1), "uV")
raw_clean.copy().pick(["Fp1", "Fp2"]).plot(duration=10, scalings=dict(eeg=100e-6));
```

**期待される結果（実測、標準偏差マイクロボルト）**：

```text
Fp1 50.6 -> 33.6 uV
O1 74.8 -> 74.8 uV
```

![図2：まばたき成分IC2の地形図と、除去前後のFp1波形](eeg-answers-figures-stage2/fig2-ica-blink.svg)

**解説**：まばたき成分は番号2（IC2）で、地形図では額に集中し、Fp1波形との相関も約0.75と最大でした。除去するとFp1の標準偏差は50.6→33.6マイクロボルト（約34%減）になり、図2右でも約9秒の大きな山が消えているのが分かります。一方O1は74.8→74.8マイクロボルトとほぼ不変で、後頭部のα波が残っていることが確認できます。「消したいものだけが消えて、残したいものが残る」のがICA除去の理想形です。Fp2も48.3→29.2マイクロボルトに減りました。

成分番号は乱数シードとデータで変わるので、「IC2がまばたき」と暗記せず、地形図（前頭部に集中）と波形（大きな山型）で毎回判断してください。除去し過ぎると脳活動まで消える点にも注意が必要です（テキスト5.2節）。

---

## 問5

**問題**：run 4、8、12を合わせて運動イメージのエポックを作り、左右想像でC3/C4のμパワーの減少率（想像中／イベント前）を求め、ERDが見えるか述べよ。

run 4、8、12はいずれも左右の運動想像のrunです。各runでエポックを作ってから結合します。

```python
epochs_list = []
for run in [4, 8, 12]:
    raw_motor = load_run(run).filter(1, 40)
    events, event_id = mne.events_from_annotations(raw_motor)
    ep = mne.Epochs(raw_motor, events, event_id={"left": 2, "right": 3},
                    tmin=-1, tmax=4, baseline=(-1, 0), preload=True,
                    picks=["C3", "C4"])
    print("run", run, "left:", len(ep["left"]), "right:", len(ep["right"]))
    epochs_list.append(ep)

epochs_motor = mne.concatenate_epochs(epochs_list)
print("合計 left:", len(epochs_motor["left"]), "right:", len(epochs_motor["right"]))

def mu_power(epochs, tmin, tmax):
    # エポックの既定multitaperは normalization="length" でsfreqで割らず160倍になるため "full" を明示
    psd = epochs.copy().crop(tmin, tmax).compute_psd(
        fmin=8, fmax=13, method="multitaper", normalization="full")
    return psd.get_data().mean(axis=(0, 2))  # 試行・周波数で平均 → [C3, C4]

for cond in ["left", "right"]:
    pre = mu_power(epochs_motor[cond], -1, 0)    # イベント前（安静）
    post = mu_power(epochs_motor[cond], 0, 2)    # 想像中
    ratio = post / pre
    print(cond, "C3: 前", f"{pre[0]:.2e}", "→ 想像中", f"{post[0]:.2e}", f"比 {ratio[0]:.2f}",
          "/ C4: 前", f"{pre[1]:.2e}", "→ 想像中", f"{post[1]:.2e}", f"比 {ratio[1]:.2f}")
```

**期待される結果（実測）**：

```text
run 4 left: 8 right: 7
run 8 left: 8 right: 7
run 12 left: 7 right: 8
合計 left: 23 right: 22
left C3: 前 4.15e-11 → 想像中 3.22e-11 比 0.78 / C4: 前 2.65e-11 → 想像中 2.19e-11 比 0.83
right C3: 前 3.82e-11 → 想像中 3.16e-11 比 0.83 / C4: 前 2.63e-11 → 想像中 2.50e-11 比 0.95
```

（μ帯域パワーの単位は V²/Hz。）

**解説**：試行数は左想像23回、右想像22回で、run 4だけ（8回／7回）の約3倍になりました。

ERDは「安静時（イベント前）に対する想像中のμパワー減少」です。C3とC4の絶対パワーの大小ではなく、各チャンネルの比（想像中0〜2秒／イベント前−1〜0秒）で見ます。比が1より小さければ減少です。なお、エポック作成時の `baseline=(-1, 0)` は電位の平均をゼロにそろえる補正で、パワーのベースライン正規化ではありません。減少率は、イベント前のパワーで割り直して初めて得られます。

- **左想像**：C3（同側）比0.78、C4（反対側）比0.83。両側とも減少していますが、反対側の方が大きい減少、とはなっていません。
- **右想像**：C3（反対側）比0.83、C4（同側）比0.95。反対側の減少が大きく、典型的なERDのパターンです。

つまりこの被験者では、想像中は両側のμパワーが下がる傾向があり、反対側優位の減少は右想像ではっきり、左想像では確認できませんでした。run 4だけ（テキスト6.2節）では左想像の反対側C4は比0.99と減少自体が見えなかったので、試行数を増やすことで「両側とも減る」という姿が見えてきた、というのが正直な読みです。被験者によっては反対側優位がもっとはっきり出ます。第3段階の分類では、このような左右のパワー比や減少率が特徴量として効いてきます。

なお、上のコードでは `compute_psd(..., method="multitaper", normalization="full")` と明示しています。エポックに対する `compute_psd` の既定はmultitaper法ですが、既定の `normalization="length"` はサンプリング周波数で正規化しないため、このデータ（160Hz）では値が160倍になり、V²/Hzとして読めません。`normalization="full"` を指定すると正しい V²/Hz になります（前後の比はどちらでも同じです）。連続データ（Raw）の `compute_psd` の既定はWelch法で、こちらは最初から V²/Hz です。推定法が違うため絶対値は完全には一致しませんが、単位と桁はそろいます。

---

## 問6

**問題**：`compute_tfr` の `n_cycles` を半分・2倍にして、時間-周波数マップの見え方がどう変わるか説明せよ。

テキスト4.2節の設定（閉眼データ、4秒エポック、O1、`freqs = 4〜30Hz`、基準は `n_cycles = freqs / 2`）で、倍率だけを変えます。

```python
epochs = mne.make_fixed_length_epochs(
    raw_closed.copy().filter(1, 40), duration=4, preload=True)
freqs = np.arange(4, 31, 1.)

for factor in [0.5, 1.0, 2.0]:
    power = epochs.copy().pick(["O1"]).compute_tfr(
        method="morlet", freqs=freqs, n_cycles=freqs / 2 * factor, average=True)
    power.plot(["O1"], title=f"n_cycles x{factor}");
```

数値でも比べます。エポックの端（0秒付近と4秒付近）はウェーブレットがはみ出す影響を受けるため、中央の1〜3秒で平均します。

```python
for factor in [0.5, 1.0, 2.0]:
    power = epochs.copy().pick(["O1"]).compute_tfr(
        method="morlet", freqs=freqs, n_cycles=freqs / 2 * factor, average=True)
    d = power.data[0]  # 形状: (周波数, 時間)
    mid = (power.times >= 1) & (power.times <= 3)
    prof = d[:, mid].mean(axis=1)  # 周波数プロファイル
    i10 = int(np.where(freqs == 10)[0][0])
    above_half = freqs[(freqs >= 6) & (freqs <= 16)][
        prof[(freqs >= 6) & (freqs <= 16)] >= prof[i10] / 2]
    print("倍率", factor, "10Hzピークパワー:", f"{prof[i10]:.2e}",
          "半値以上の周波数:", above_half.tolist(),
          "10Hzの時間変動(CV):", round(float(d[i10, mid].std() / d[i10, mid].mean()), 2))
```

**期待される結果（実測）**：

```text
倍率 0.5 10Hzピークパワー: 8.57e-08 半値以上の周波数: [6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0] 10Hzの時間変動(CV): 0.21
倍率 1.0 10Hzピークパワー: 1.50e-07 半値以上の周波数: [9.0, 10.0, 11.0] 10Hzの時間変動(CV): 0.18
倍率 2.0 10Hzピークパワー: 2.48e-07 半値以上の周波数: [9.0, 10.0, 11.0] 10Hzの時間変動(CV): 0.16
```

![図3：n_cyclesを半分・基準・2倍にした時間-周波数マップ（閉眼O1、色スケール共通）](eeg-answers-figures-stage2/fig3-tfr-ncycles.svg)

**解説**：αピークの位置はどの設定でも10Hzで変わりませんが、**帯の太さと時間方向の滑らかさ**が変わります。

- **半分（10Hzで2.5周期）**：αの帯が周波数方向に太くぼやけます。半値以上の範囲は6〜13Hzまで広がり、ピークの半値幅（補間で約8.5Hz）も最大です。その代わり時間方向の細かい変動は残り、10Hzパワーの時間変動（CV＝標準偏差/平均）は0.21と最大です。時間分解能優先の設定です。
- **基準（10Hzで5周期）**：帯は9〜11Hz程度（半値幅約3.8Hz）に絞られます。
- **2倍（10Hzで10周期）**：帯がさらに細く鋭くなります（半値幅約2.2Hz）。一方で時間方向は滑らかになり、CVは0.16まで下がります。周波数分解能優先の設定です。

つまり `n_cycles` は「時間と周波数のどちらを細かく見るか」のトレードオフを決めるつまみです。刺激に対する反応のタイミングを見たい場合は小さめ、帯域の切り分けを正確にしたい場合は大きめが向きます。

注意点が2つあります。1つ目は、ピークパワーの絶対値が設定で変わること（8.6×10⁻⁸→1.5×10⁻⁷→2.5×10⁻⁷）です。これはα波自体が強くなったのではなく、長いウェーブレットほどエネルギーがピーク周波数に集中して見えるためで、設定の違うマップ同士で明るさの絶対値を比べるのは危険です。2つ目は端の影響で、エポックの先頭・末尾付近はウェーブレットが区間外にはみ出すため信用できず、`n_cycles` が大きいほどその範囲も広がります。上の数値比較で中央1〜3秒だけを使ったのはそのためです。
