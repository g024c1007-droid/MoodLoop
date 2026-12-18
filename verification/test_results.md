# 自動テスト結果

| 実行日 | 環境 | 結果 |
|---|---|---|
| 2026-10-01 | Windows / Python 3.12.14 / pytest 9.1.1 | 15 passed, 1 warning |
| 2026-12-18 | Linux / Python 3.12.16 / pytest 9.2.0 | 15 passed, 2 warnings |

テスト内容：入力検証5件、特徴量処理3件、モデル4件、予測結果表示2件、Streamlit状態維持1件。

実行コマンド：`python -m pytest -q -p no:cacheprovider`

12月の再検証ではStreamlit 1.68.0の相対パス解決方法に対応し、テスト内のapp.pyへの参照を絶対パスに変更した。アプリ実装と機械学習ロジックは変更していない。警告2件はpytestプラグインの非推奨APIおよびjoblibの物理コア数取得に関する警告。

10月はCodex、12月はChatGPTが実行した。本人によるテスト実施を示すものではない。全画面のブラウザ実機操作・負荷試験は未実施。
