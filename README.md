# MoodLoop（ムードループ）

気分と生活習慣の記録から、生活パターンと気分の関連を可視化する機械学習Webアプリです。Python・Streamlit・scikit-learnを用いた個人制作の学習プロジェクトです。

生活状況と気分の関係を自分で振り返るきっかけを提供することを目的としています。**医療・心理診断や治療を目的とするものではありません。**

![デモモードのホーム画面](screenshots/01_home.jpg)

## 主な機能

| 機能 | 内容 |
| --- | --- |
| 記録・履歴 | 気分スコア、睡眠、画面利用時間、外出、運動などを記録し、履歴を絞り込み・CSV出力 |
| 低気分予測 | Random Forestによる、気分スコア1〜2をラベルとする二値分類 |
| 気分傾向分析 | 生活条件の組み合わせごとの平均気分・低気分割合を集計 |
| 生活パターン分析 | K-meansで生活条件の似た記録を分類し、PCAで可視化 |
| モデル評価 | Accuracy、Precision、Recall、F1、ROC-AUC、混同行列、Silhouetteを表示 |
| デモ／個人モード | 合成データ300件で試用可能。個人記録はローカルCSVに分離 |

<details>
<summary>画面例（合成データ）</summary>

**記録履歴**

![記録履歴](screenshots/03_history.jpg)

**生活パターン分析**

![生活パターン分析](screenshots/06_cluster_analysis.jpg)

</details>

## 技術構成

- Python 3.12 / Streamlit
- pandas、NumPy（データ処理）
- scikit-learn（Random Forest、K-means、PCA、前処理パイプライン）
- matplotlib（可視化）、joblib（モデル保存）、pytest（自動テスト）

```mermaid
flowchart LR
    A[記録入力] --> B[入力検証]
    B --> C[ローカルCSV]
    D[合成デモCSV] --> E[データ処理]
    C --> E
    E --> F[Random Forest]
    E --> G[K-means]
    E --> H[傾向集計]
    F --> I[Streamlit 表示]
    G --> I
    H --> I
```

機械学習の特徴量には気分スコア（正解ラベル）やメモを含めず、数値とカテゴリ変数を前処理パイプラインで扱います。分類の学習・評価データは層化抽出で分割し、少数クラスへの重み付けを設定しています。

## モデル評価

AI生成の**合成データ300件**（通常270件・低気分30件）を用い、学習240件・評価60件に分割しました。

| 指標 | 2026-10-01（Windows） | 2026-12-18（Linux） |
| --- | ---: | ---: |
| Accuracy | 0.833 | 0.900 |
| Precision | 0.250 | 0.500 |
| Recall | 0.333 | 0.167 |
| F1 | 0.286 | 0.250 |
| ROC-AUC | 0.676 | 0.685 |
| Silhouette（3クラスタ） | 0.112 | 0.112 |

評価環境の依存ライブラリのバージョンが異なり、Random Forestの結果に差が生じています。詳細は [初回評価JSON](verification/model_evaluation.json) と [再検証JSON](verification/recheck_20261218.json) を参照してください。

通常とだけ予測してもAccuracyは0.900となるため、正解率のみで性能を評価できません。低気分のRecallが低く、クラスタの分離も明確ではありません。合成データでの評価であり、実利用者での有効性や因果関係は実証していません。

## 起動方法

Python 3.12を推奨します。リポジトリをクローンし、ルートディレクトリで実行してください。

```bash
git clone https://github.com/g024c1007-droid/MoodLoop.git
cd MoodLoop
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Linux/macOS:

```bash
.venv/bin/python -m pip install -r requirements-tested.txt
.venv/bin/python -m streamlit run app.py
```

表示されるローカルURLをブラウザで開いてください。初期状態はデモモードです。APIキーや外部サービスへの接続は不要です。

- `requirements.txt`：元の依存定義
- `requirements-lock.txt`：2026-10-01のWindows検証環境の固定一覧（ハッシュ付きロックではありません）
- `requirements-tested.txt`：2026-12-18のLinux再検証で使用した直接依存バージョン

個人記録CSVや学習済みモデルは含めておらず、必要に応じ起動・学習時に生成します。認証、ユーザー別ストレージ、同時更新制御は未実装のため、**複数人が利用する公開サーバーにはそのまま配置しないでください。** 自分のPCでの試用を想定しています。

## 自動テスト

```bash
python -m pytest
python verify_models.py
```

仮想環境を有効化して実行するか、上記の仮想環境内のPythonを直接指定してください。

2026-12-18に公開準備用コピーで再検証し、**15件成功（警告2件）**。入力検証、特徴量処理、モデル学習、予測表示、画面間のモード維持を対象とします。[テスト結果](verification/test_results.md)

## ファイル構成

```text
app.py            # Streamlitアプリの起点
views/            # 各画面
src/              # データ処理・入力検証・機械学習・可視化
data/             # 合成デモデータ
tests/            # 自動テスト
verification/     # 評価・テスト結果
screenshots/      # 合成データでの画面例
verify_models.py  # モデル評価の再実行
```

## 制作体制とAIの活用

- 制作期間：2026年7月〜8月
- 制作体制：個人制作（1名）
- 本人の担当：企画、企画書作成、UIの検討・調整
- ChatGPT：コード生成、デモデータ作成、技術提案（Streamlit・Random Forest・K-meansなど）
- Codex / ChatGPT：提出用資料整備、テスト・評価の検証、GitHub公開準備

実装や技術選定にはAIの支援を利用しており、すべてを本人が手書きで実装・独自選定したものではありません。

[参考資料](references.md) | [設定案内](CONFIG.example.md)
