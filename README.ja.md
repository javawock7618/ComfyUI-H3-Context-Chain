# ComfyUI-H3-Context-Chain

ComfyUI で **MiniMax-H3（Ref2VA）** を使って **15秒以上の長尺動画** を生成するためのオールインワンカスタムノードです。**Chained Context Windows（CCW）** による逐次ウィンドウ生成・**Audio-Driven** 生成・サンプラー・2パス目 Latent Upscale・VAE/音声デコード・VideoDeflicker を 1 ノードに統合し、オーバーラップ平均化による残像（二重露光）や長尺時の VRAM 逼迫を抑えます。

---

## 主な特徴

- **Chained Context Windows（`chained-ccw`）**：オーバーラップ区間の予測を毎ステップ平均化するのではなく、時間順に 1 ウィンドウずつデノイズして引き継ぎます。動きや姿勢が変わる境界での二重露光（残像）を防ぎつつ、ピーク VRAM を概ね 1 ウィンドウ分に抑えます。
- **単一パスモード（`none` / コンテキストチェーンなし）**：`Fuse` を **`none`** にするとウィンドウ分割を無効化し、`Global Prompt` ＋ `Window #1` のみでフル尺を一括生成します。Ref2VA・Audio-Driven・2パス目アップスケール・Deflicker はそのまま活かせます。
- **ネイティブ Context Windows 切替にも対応**：従来の `IndexListContextHandler`（`pyramid` / `overlap-linear` / `flat` / `relative`）や `freenoise` の ON/OFF にも切り替えられるため、挙動比較が可能です。
- **Audio-Driven モード（`Audio 1 Mode`: `reference` / `driven`）**：`ref_audio_1` が接続され（上流ノードが有効な状態）、従来の Ref2VA 参照音声コンディショニング（`reference`）か、入力音声を直接 AV の音声 Latent にエンコードして映像を駆動する **`driven`** モードかを切り替えられます（強度調整 `Audio Driven Str` 対応）。
- **オールインワンパイプライン（`ComfyUIH3ContextChain`）**：Ref2VA 参照エンコード、ウィンドウ別 Conditioning（`Global Prompt` ＋ `Window #1..N`）、1パス目サンプリング、2パス目 Latent Upscale（`MiniMaxH3LatentUpscaleWithModel`）、映像/音声 VAE デコード、任意での `VideoDeflicker` までを 1 ノードで完結します。
- **1パス目音声の保護とサニタイズ**：音声は 1パス目のクリーンな音声 Latent からデコードし、`NaN`/`Inf` をサニタイズしてから出力するため、2パス目や後段エンコードでの音声破綻を防ぎます。
- **タイムライン可視化・`Fit Win`・`SAMPLER & UPSCALE` パネル**：各ウィンドウの時間帯とオーバーラップ区間をタイムラインに表示し、末尾の引き戻しがあるときは **`Fit Win`** ボタン 1 つで尺を変えずに `Ctx Len` / `Overlap` を最適化できます。`SAMPLER & UPSCALE` カードは `Compact` / `Expand` 折りたたみ、32-bit シード生成、自動ランダム/固定切替に対応しています。

---

## インストール方法

1. `ComfyUI-H3-Context-Chain` フォルダを `ComfyUI/custom_nodes/` に配置してください。
2. ComfyUI を再起動し、ブラウザで強制リロード（`Ctrl + F5`）を実行します。
3. ノード検索メニューから **`ComfyUI-H3-Context-Chain`** を追加してください。

---

## 使い方

### 1. モデル・VAE・各種入力の接続
- **`model`**, **`clip`**, **`vae_video`**, **`vae_audio`**：MiniMax-H3 Ref2VA モデルと Video VAE / Audio VAE を接続します。
- **任意入力**：必要に応じて `ref_image_1..9`、`ref_video_1..3`、`ref_video_audio_1..3`、`ref_audio_1..3`、`latent_upscale_model`、`optical_flow_model`、または外部上書き入力（`width_in`、`height_in`、`duration_in`、`ctx_len_in`、`overlap_in`、`prompt_global`、`prompt_1..9`）を接続します。接続に応じて動的スロット（`_1` -> `_2` -> ...）が自動拡張されます。

### 2. 尺・解像度・Context Window の設定
- **`Dur (s)`**（例：`15.0` 秒）、**`Width`**、**`Height`**（32 の倍数）を設定します。
- **`Ctx Len`**（既定 `124` フレーム、`17k + 5` グリッド）と **`Overlap`**（既定 `39` フレーム）を設定します。
- 末尾ウィンドウの引き戻しが出て **`Fit Win`** ボタンが表示された場合は、クリックするだけで目標尺を維持したまま割り切れる `Ctx Len` / `Overlap` に調整できます。

### 3. Global Prompt と Window #N Prompt の記述
- **`Global Prompt`**：全編共通の被写体定義（`Subject 1` / `Picture 1` など）、背景・カメラ固定の方針、ベース環境音などを記述します。
- **`Window #N`**：各時間帯の具体的な動作、姿勢の変化、発話セリフ（`<d>...</d>`）を記述します。
- ウィンドウ境界での残像を抑えるため、前後のウィンドウで姿勢や動きのつながりが自然になるように記述するのが効果的です。

### 4. Audio-Driven 生成（`ref_audio_1`）
- `SAMPLER & UPSCALE` パネル内に **`Audio 1 Mode`** と **`Audio Driven Str`** が常時表示されます。`ref_audio_1` が未接続、または上流の Audio Loader が Bypass / Mute のときは自動でグレーアウトされ操作無効になります。
- `ref_audio_1` に有効な `AUDIO` を接続すると **`Audio 1 Mode`** が操作可能になります：
  - **`reference`**（既定）：従来どおり Ref2VA の参照音声（`minimax_refs`）として使用します。
  - **`driven`**：`ref_audio_1` を `vae_audio` でエンコードし、初期 AV Latent の音声側として直接使用します。入力音声に合わせたリップシンクやリズム・発話タイミングでの映像生成が可能です。
- `driven` 選択時は **`Audio Driven Str`**（`0.00`〜`1.00`、既定 `1.00`）も有効になります。`1.00` で入力音声 Latent を全ウィンドウで完全ロックし、下げると一部デノイズを許容して馴染ませられます。

### 5. `SAMPLER & UPSCALE` の設定と出力の接続
- **`Fuse`** は **`chained-ccw`**（既定）のままにすると、平均化なしの逐次生成で動作します（`Anchor V = 1.00`、`Anchor A = 1.00`、`Audio Fade = 2`、`Win Seed+ = True`）。
- `Sampler`（`res_multistep`）、`Scheduler`（`simple`）、`Steps`（8-step Turbo 構成なら `8`）、`Seed`（シャッフルアイコンのクリックで実行ごと自動ランダム/固定を切替、`Shift + クリック` で即座に再抽選）、`Latent Upscale`、`Tiled Decode`、`Deflicker`（既定 `1.00`、`optical_flow_model` 未接続時は自動スキップ）を調整します。
- 出力の **`image`**、**`audio`**、**`fps`**（`24.0`）をそのままプレビューや動画保存ノードへ接続してください。

---

## スタンドアロン版ノード：`ComfyUI-H3-Context-Chain (Standalone)`

本パックには、AIO 版に加えて **`MODEL → MODEL`** のパッチノード **`ComfyUI-H3-Context-Chain (Standalone)`**（`ComfyUIH3ContextChainStandalone`）も同梱しています。ComfyUI 標準の `MiniMaxH3ContextWindows` に **`chained-ccw`** を追加した上位互換ノードとして動作し、ネイティブのコンディショナー、サンプラー（`KSampler` / `SamplerCustomAdvanced`）、LoRA、Audio-Driven 構成などを自由に組み合わせられます。

- **入れ替え利用**：既存ワークフローの `MiniMaxH3ContextWindows` の代わりに `MODEL` 経路へ挟むだけで動作します（二重分割を防ぐため標準の `MiniMaxH3ContextWindows` とは併用しないでください）。
- **方式切替**：`fuse_method` を **`chained-ccw`** にすると平均化なしの逐次ウィンドウ生成、**`none`** にするとパッチを外した素通し（パススルー）、それ以外（`pyramid` / `overlap-linear` / `flat` / `relative`）を選ぶとネイティブ Context Windows 方式で動作します。
- **ネイティブ構成との親和性**：
  - 単一プロンプトのほか、`ConditioningCombine` でまとめた複数コンディショニングのウィンドウ別割り当て（`split_conds_to_windows = True`）に対応。
  - 上流から渡された `denoise_mask`（Audio-Driven の音声マスク等）を各ウィンドウへ引き継ぎ可能。
  - 2パス目の Latent Upscale サンプラーにも同じパッチ済み `MODEL` をそのまま流用できます。

---

## 同梱ワークフロー

`workflows/` フォルダにサンプルワークフローを同梱しています：

- **`workflows/ComfyUI-H3-Context-Chain.json`**：AIO 版（`ComfyUI-H3-Context-Chain`）のフル構成ワークフロー（ウィンドウ別プロンプト、各種リファレンス入力、2パス目 Latent Upscale、Deflicker 対応）。
- **`workflows/ComfyUI-H3-Context-Chain_Standalone.json`**：スタンドアロン版（`ComfyUI-H3-Context-Chain (Standalone)`）のシンプル構成ワークフロー（標準 `MiniMaxH3ReferenceToVideo` ＋ `SamplerCustomAdvanced`）。

---

## 技術解説

- **H3 フレーム格子・映像 Latent・40Hz 音声 Latent の同期**：MiniMax-H3 は `24 fps` で `17k + 5` フレーム格子（映像時間 Latent は `video_latent_t` により `5k + 2`）と `40 Hz` の音声 Latent トークンを扱います。各ウィンドウの Latent 範囲から `17` フレーム単位のブロックと対応する音声 Latent 範囲を算出し、動画と音声の位相を合わせて切り出し・連結します。
- **逐次 CCW とネイティブ平均化の違い**：ComfyUI 標準の `IndexListContextHandler`（`split_conds_to_windows=True`）は、オーバーラップ区間で前後ウィンドウの予測を毎ステップ平均化するため、動きや姿勢が大きく変わる境界で二重露光のような残像が出やすくなります。`chained-ccw` では平均化用の `context_handler` を外し、前ウィンドウで確定したオーバーラップ領域を次ウィンドウの先頭にコピーしたうえで `denoise_mask`（`1.0 - anchor_strength`）で固定し、新規生成部分のみを CPU 上の出力バッファ（`out_v`, `out_a`）へ順次コミットします。
- **Audio-Driven Latent 注入**：`driven` モードでは、`ref_audio_1` を `minimax_refs` へは登録せず、`vae_audio` のサンプルレートに合わせてリサンプリング・エンコードし、ターゲット尺の `40 Hz` 音声 Latent 長（`audio_t`）に合わせてトリムまたは末尾パディングして初期 AV Latent に配置します。CCW・ネイティブ Context Windows ともに `NestedTensor` 形式の `denoise_mask` を生成し、映像側のマスクは `1.0`（オーバーラップ固定区間を除く）のまま音声側のマスクを `1.0 - audio_driven_strength` に設定することで、1パス目・2パス目を通して入力音声を保持しながら映像を同期生成します。
- **VRAM 抑制とキャッシュ解放**：フル尺の出力バッファを CPU 側に保持し、ウィンドウごとに中間 GPU テンソルを解放（`del` および `comfy.model_management.soft_empty_cache()`）することで、動画長が 15 秒・20 秒と伸びても GPU メモリ使用量が 1 ウィンドウ分に収まりやすくなります。
- **2パス目 Latent Upscale と VideoDeflicker**：`enable_latent_upscale` が有効で `latent_upscale_model` が接続されている場合、1パス目の映像 Latent を `MiniMaxH3LatentUpscaleWithModel` でアップスケールし、1パス目の音声 Latent と再結合したうえで `upscale_steps` / `upscale_denoise` で 2パス目を実行します。その後、`VAEDecode`（または `VAEDecodeTiled`）と `VAEDecodeAudio` を行い、`enable_deflicker` 有効かつ `optical_flow_model` 接続時に `VideoDeflicker` を適用します。

---

## 補足

このカスタムノードは **Gemini** を使用して作成しました。

---

## ライセンス

本プロジェクトは **GNU General Public License v3.0（GPL-3.0）** のもとで公開されています。[LICENSE](LICENSE) および英語版ドキュメント [README.md](README.md) を参照してください。
