# EEGデータサイエンス勉強ノート

脳波（EEG）データサイエンティストを目指すための勉強記録です。
Kaggleでの機械学習の基礎を土台に、信号処理と脳波の基礎を段階的に学び、最終的には「判定はMLモデル、状態の応答はLLM」という形のものを作ることを目標にしています。

## 内容

- [勉強計画（6段階）](study-plan.md) — 全体のロードマップ
- [第1段階テキスト：脳波の基礎とMNE-Python入門](stage1-textbook.md)（[PDF版](eeg-stage1-textbook.pdf)） — 脳波の発生メカニズム（視床-皮質ループ、Ag/AgCl電極の界面など）と、PhysioNet公開データを使ったMNE-Pythonの演習

- [第2段階テキスト：信号処理](stage2-textbook.md) — フィルタ、FFT/PSD、ウェーブレット、ICA、エポック/ERP
- [第3段階テキスト：公開データで分類モデルを作る](stage3-textbook.md) — 帯域パワー特徴量、古典ML、被験者分割交差検証とリークの罠
- [第4段階テキスト：Kaggle BCI実践](stage4-textbook.md) — HMS等の過去コンペを教材にする学び方
- [第5段階テキスト：LLM連携](stage5-textbook.md) — 判定はML、説明はLLM。JSON受け渡しと不確実性の扱い
- [第6段階テキスト：ポートフォリオ化](stage6-textbook.md) — GitHub公開、README、デバイス連携デモ

- [第1段階 練習問題 解答例](stage1-answers.md)
- [第2段階 練習問題 解答例](stage2-answers.md)
- [第3段階 練習問題 解答例](stage3-answers.md)
- [第4段階 練習問題 解答例](stage4-answers.md)
- [第5段階 練習問題 解答例](stage5-answers.md)
- [第6段階 練習問題 解答例](stage6-answers.md)

- [付録：脳波データのファイル形式とファイル名](appendix-file-formats.md) — EDF形式と `S001R01.edf` のようなファイル名の読み方
- [付録：脳波をどのように分析したら何に使えるか](appendix-eeg-applications.md) — P300・α波・睡眠判定・BCI・てんかん・感情推定など、研究で分かっていることと限界、実用化段階の整理

## 環境

- Python 3.12（最新版ではなく、ライブラリ対応が安定しているバージョン）
- macOSでは `uv` で仮想環境を作り、`uv pip install ...` でパッケージを入れます。詳しくは第1段階テキストの2.2節を参照してください。
