# 設定例（秘密の値は含みません）

このアプリに必須の環境変数はありません。.envは不要です。
APIキー・認証情報の設定はありません。

設定箇所: src/config.py
- DATA_DIR: アプリ直下のdataフォルダー
- MODEL_DIR: アプリ直下のmodelsフォルダー
- RANDOM_STATE: 再現用の乱数シード
- DEMO_RECORD_COUNT: 合成データ生成件数

必要なフォルダー・空の個人CSVはアプリが作成します。
DB接続・マイグレーションは不要です。
