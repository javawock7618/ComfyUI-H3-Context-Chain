# ComfyUI-H3-Context-Chain

**Language:** [English](README.md) | **日本語 (Japanese)**

MiniMax-H3 Ref2VA 向けのオールインワン ComfyUI カスタムノードパックです。**逐次連結型コンテキストウィンドウ（`chained-ccw`）**、**Pass 2（Latent Upscale）独立分割（`Up Fuse`）**、**Audio-Driven（音声駆動）生成**、**内蔵インライン `TAEH3` ＋ `Audio VAE` ライブ／レジュームプレビュー（`Fast` / `12fps` 切替対応）**、**2 カラム `Side / Stack` UI**、**電源断耐性のある 2 層コンディショニングキャッシュ**、および **Nodes 1.0 / Nodes 2.0（Frontend 1.61+）完全対応 UI** を備えています。

以下の 2 ノードを同梱しています：
1. **`ComfyUI-H3-Context-Chain`**（`ComfyUIH3ContextChain`）：Ref2VA コンディショニング、インタラクティブ・タイムライン、内蔵サンプラー、Pass 2 Latent Upscale（1パス目クリーン音声保護付き）、VAE デコード、VideoDeflicker までを 1 ノードで完結するオールインワン版。
2. **`ComfyUI-H3-Context-Chain (Standalone)`**（`ComfyUIH3ContextChainStandalone`）：ComfyUI 標準の `MiniMaxH3ContextWindows` とそのまま差し替えて使える `MODEL → MODEL` パッチ版。

---

## 主な特徴

* **逐次連結型コンテキストウィンドウ（`chained-ccw`）**：標準の重なり平均化を行わず、ウィンドウ 1 を最後まで描き切ってから重複部分をロック（`anchor_strength` / `audio_anchor_strength`）して次ウィンドウへ引き継ぎます。二重像・残像を防ぎつつ 1 ウィンドウ分の VRAM で長尺生成が可能です。
* **Pass 2 独立分割（`Up Fuse` / `upscale_fuse_method`）**：Pass 1（`Fuse`）と Pass 2（Latent Upscale）の分割方式を個別に指定できます。**Pass 1 = `none`（単一パス・繋ぎ目ゼロ）＋ Pass 2 = `chained-ccw`** の構成により、高解像度アップスケール時の 3D Attention 計算量増大と VRAM 溢れ（共有メモリへのスワップ）を防ぎます。
* **Pass 2 ウィンドウ自動最適化**：`Fuse = none` かつ `Up Fuse` が分割モードのとき、`Dur`・`Up Fuse`・`Latent Upscale` を切り替えると、基準値 `124/39` を起点に末尾引き戻しゼロの最適な `Ctx Len` / `Overlap` へ自動再計算・適用します。
* **Audio-Driven モード（`Audio 1 Mode`）**：`ref_audio_1` の扱いを `reference`（Ref2VA 参照）と `driven`（40 Hz 音声 Latent へ直接エンコード＋`Audio Driven Str` マスク制御）で切り替え可能。未接続・上流 Bypass / Mute 時は自動でグレーアウトします。
* **v0.2.0 高速化・VRAM 効率化エンジン**：
  * **実行跨ぎ CPU LRU キャッシュ**：プロンプトや参照素材が同じなら、シードやステップ数・Upscale 設定を変えた再実行時に Ref2VA VAE エンコードと CLIP（Qwen3-VL）推論を完全スキップ（GPU VRAM 占有ゼロ）。
  * **不要テンソルの早期解放＆単体デコード**：Pass 1 終了直後に映像 Latent を解放して Pass 2 のピーク VRAM を抑制し、`VAEDecode` / `VAEDecodeAudio` には必要な単体テンソルのみを渡します。
  * **Driven 音声デコード省略高速パス**：`audio_mode = driven` かつ `audio_driven_strength = 1.0` のとき、`VAEDecodeAudio` をバイパスして元音声を無劣化・高速出力します。
  * **適応型 VRAM キャッシュ解放＆リサイズ前動画スライス**：不要な CUDA アロケータ解放待ちを削減し、`ref_video` は Lanczos リサイズ前に `17k + 5` 格子へ切り詰めます。
* **内蔵インライン・ライブ＆レジュームプレビュー（`PREVIEW`）**：ノード内で映像＋音声をループ再生できる専用プレイヤーを内蔵（`TAEH3` / `Latent2RGB` ＋ DiT 非追い出し GPU `Audio VAE`）。1 クリックの **`Fast` / `12fps`** 切替、サンプリング中ゼロ負荷の **`Hide` / `Show`**、シークバー、コマ送り（`◀|` / `▶` / `|▶`）、ミュート・音量永続保存、全画面表示、およびレジューム時のウィンドウ別再生（`W1`..`Wn` / `All`）に対応しています。
* **モダン 2 カラム UI（Nodes 1.0 / Nodes 2.0 完全対応）**：左にパラメータ・プレビュー・サンプラー、右にタイムライン・プロンプトを並べる **`⇆ Side` / `⇅ Stack`** 切替レイアウト（ドラッグ幅調整対応）、5 列コンパクトパラメータ、余白ゼロ＆ワイヤー保護対応の I/O 折りたたみ（`▾ I/O` / `▸ I/O`）、`Ctrl+C` / `Ctrl+V` 複製保護を備えています。

---

## 使い方ガイド

### 1. 基本構成（AIO 版：`ComfyUI-H3-Context-Chain`）
1. `model`・`clip`・`vae_video`・`vae_audio` を接続します。
2. 必要に応じて `latent_upscale_model`（Pass 2 アップスケール用）と `optical_flow_model`（`VideoDeflicker` 用）を接続します（未接続または OFF 時は安全にスキップ）。
3. 参照素材（`ref_image_1..9` / `ref_video_1..3` / `ref_audio_1..3`）や外部入力（`duration_in` / `width_in` / `height_in` / `ctx_len_in` / `overlap_in` / `prompt_global` / `prompt_1..9`）を接続します（動的スロットは接続に応じて自動増殖）。
4. `Dur (s)`・`Width`・`Height`・`Fuse`・`Up Fuse` を設定し、**Global Prompt** および各ウィンドウのプロンプトを入力して実行します。

### 2. おすすめの `Fuse` ＋ `Up Fuse` 組み合わせ
* **15 秒前後まで（高画質・高速・残像ゼロ）**：`Fuse = none` ＋ `Up Fuse = chained-ccw`（Pass 1 は分割なしで一括生成し、負荷の重い高解像度 Pass 2 のみ自動最適化された CCW ウィンドウで分割処理）。
* **15 秒以上の長尺・シーン切替あり**：`Fuse = chained-ccw` ＋ `Up Fuse = same`（または `pyramid`）。
* **ネイティブ平均化を使う場合**：`Fuse = pyramid` / `overlap-linear` ＋ `FreeNoise = OFF`（日本語セリフ等の安定性向上）。

### 3. Audio-Driven モード（`ref_audio_1`）
* `ref_audio_1` に音声を接続すると `SAMPLER & UPSCALE` 内の項目が有効化されます：
  * **`reference`**：声質や雰囲気の参照として Ref2VA コンディショニングへ渡します。
  * **`driven`**：音声を 40 Hz 音声 Latent にエンコードして初期 Latent に配置し、`Audio Driven Str` で保持強度を制御します（`1.00` = 元音声を完全保持＋`VAEDecodeAudio` をバイパスして高速・無劣化出力、`0.70〜0.90` = 映像に合わせた軽い馴染ませ）。

### 4. スタンドアロン版（`ComfyUI-H3-Context-Chain (Standalone)`）
標準の `MiniMaxH3ContextWindows` の代わりに `MODEL` 経路へ挟むだけの **`MODEL → MODEL`** パッチノードです（標準ノードと同時併用はしないでください）：
* `fuse_method` で `chained-ccw` / `none`（パススルー）/ ネイティブ方式（`pyramid` / `overlap-linear` / `flat` / `relative`）を自由に切り替え可能。
* `KSampler` / `SamplerCustomAdvanced` / `BasicGuider` / `CFGGuider` / `ConditioningCombine`（`split_conds_to_windows = True`）/ Audio-Driven の `denoise_mask` / 2パス目 Latent Upscale とそのまま組み合わせて動作します。

---

## 技術解説

### 1. MiniMax-H3 ネイティブ仕様との完全整合（`17k + 5` / `40 Hz`）
* **フレーム＆Latent 格子**：24 fps の指定秒数を `frame_count = 17k + 5`（`video_latent_t = 5k + 2`）へ切り上げ、ComfyUI ネイティブの `MiniMaxH3ContextWindows`（`STATIC_STANDARD` スケジュール・末尾引き戻し含む）と Python / JS 双方で完全一致させています。
* **40 Hz 音声 Latent 同期**：各映像ウィンドウ `[s_lat, e_lat)` に対応する音声 Latent スライス `[s_aud, e_aud)` をブロック境界フレームから `round(frame * 40 / 24)` で算出し、長尺でも音ズレを防ぎます。

### 2. 逐次連結型コンテキストウィンドウ（`chained-ccw`）
* ネイティブ方式のように全ステップで全ウィンドウを平均化せず、ウィンドウ `i` を最終ステップまで生成してから重複末尾をウィンドウ `i+1` の先頭へ転写し、`NestedTensor` の `denoise_mask`（映像 `1.0 - anchor_strength`、音声 `1.0 - audio_anchor_strength`）でロックします。
* 音声境界のクロスフェード（`audio_crossfade` トークン）は `float32` で線形補間してから元の `dtype`（`bfloat16` / `float16`）へ戻すことで、精度劣化やノイズを防止しています。
* スタンドアロン版は `WrappersMP.OUTER_SAMPLE` ラッパーとして実装し、最新 `comfy/samplers.py` の `**kwargs`（`latent_shapes` のウィンドウ形状更新）および `comfy.utils.pack_latents` / `unpack_latents`（パック前の `denoise_mask` フル形状ブロードキャスト含む）に完全対応しています。

### 3. Pass 2 独立分割（`upscale_fuse_method`）と自動フィット
* 既存 v0.1.x ワークフローのウィジェット順互換性を保つため、`upscale_fuse_method` は `INPUT_TYPES["required"]` 末尾（デフォルト `"same"`）に配置しています。
* Pass 2 では `MiniMaxH3LatentUpscaleWithModel` で映像 Latent（`p1_v`）のみを拡大し、CPU 退避していた 1 パス目音声 Latent（`p1_a_cpu`）を拡大後映像と同一デバイスへ揃えてから `NestedTensor` を構築します（`cuda:0` / `cpu` 不一致による `pack_latents()` クラッシュを防止）。
* `Fuse = none` で Pass 1 コンディショニングが 1 本の状態で Pass 2 にネイティブ CW を選んだ場合でも、`_run_native_cw_pass` 側で `split_conds_to_windows = len(conditioning) > 1` とガードし、全 Pass 2 ウィンドウへ安全に適用します。
* フロントエンドの `autoFitPass2WindowIfNeeded()` は毎回標準の `124/39` を基準に探索するため、`Dur` や `Up Fuse` を繰り返し切り替えてもウィンドウ値がドリフトしません。

### 4. v0.2.0 高速化・省メモリ設計
* **実行跨ぎ CPU LRU キャッシュ（`_H3CC_COND_CACHE` / `_H3CC_DRIVEN_AUDIO_CACHE`）**：
  * 参照画像・参照動画・音声の高速フィンガープリント（`_fingerprint_tensor`：形状・dtype・64 点ストライドサンプル＋末尾要素を `blake2b` ハッシュ、処理時間 0.2 ms 未満）とモデル ID・解像度・プロンプト群をキーに、直近 2 件を CPU メモリ上にキャッシュします（GPU VRAM 占有ゼロ）。
  * シードガチャやステップ数・サンプラー・Upscale 設定のみを変更した再実行では CLIP（Qwen3-VL）と Ref2VA の VAE エンコードを丸ごとスキップし、1 回あたり約 10〜35 秒の短縮が見込めます。
* **不要テンソルの早期解放と単体デコード**：
  * Pass 1 終了直後に音声 Latent（`p1_a_cpu`）だけを切り出して `pass1_latent` / 初期 `latent` を即 `del`。Latent Upscale 後に `p1_v` を、Pass 2 完了後に `pass2_latent`・`combined_cond` を即解放します。
  * `VAEDecode` / `VAEDecodeTiled` には映像単体、`VAEDecodeAudio` には `p1_a_cpu` 単体のみを渡すことでピーク VRAM と共有メモリへのスワップを抑制します。
* **適応型 CUDA キャッシュ解放（`_maybe_soft_empty_cache`）**：
  * CCW ウィンドウ間では空き VRAM が `2.5 GB` 未満のときだけ `soft_empty_cache()` を呼び、余裕がある GPU での不要な再割り当てオーバーヘッドを回避します（Pass 1 → Pass 2 → Decode のフェーズ境界では確実にフラッシュ）。
* **`ref_video` のリサイズ前スライス**：参照動画を Lanczos リサイズする**前**に `min(N, frame_count)` および `17k + 5` 格子へ切り詰めることで、破棄フレーム分のリサイズ計算と RAM を削減します。
* **Driven 音声デコード高速パス**：`audio_mode = driven` かつ `audio_driven_strength >= 0.999` のとき、元音声 `ref_audio_1` をアライン済み尺へトリム／パディング＆サニタイズ（`nan_to_num` + `clamp(-1, 1)`）してそのまま返し、`VAEDecodeAudio` のロード・デコード時間を省略します。
* **フロントエンド軽量化＆保護（`web/h3_context_chain.js`）**：
  * ポーリング間隔を `200 ms → 500 ms` へ緩和し、`document.hidden` 時およびグラフ未所属ノード時は即スキップ。
  * Nodes 2.0 の I/O 折りたたみはカード要素の変化・未適用検知時のみ実行し、`display: none` を使わない 0px レイアウト折り畳みでタブ切替時のワイヤー切断を防止。スピンボタン参照のキャッシュ化により毎周期の `querySelectorAll()` を廃止しています。
  * `node.properties` 内の `aux_id` / `cnr_id` / `ver` が `null` の場合は自動削除し、`Ctrl+C` 複製時の Zod スキーマ検証エラーを防止しています。


### 5. v0.3.0 高速化・GC 防止・オプショナル CodecOPSD ブリッジ
* **クローン `ModelPatcher` のクリーン解放（`_release_cloned_patcher`）＆ ステップキャッシュ分離（`_reset_step_cache_options`）**：
  * 一時クローンした `ModelPatcher` の循環参照（`wrappers` / `context_handler` 等）を `finally:` で確実に切り離し（`ModelPatcher.__del__` が参照する必須キーは保持）、連続生成時の `Potential memory leak detected with model MiniMaxH3, doing a full garbage collect` による数秒フリーズを防止します。
  * CCW の各ウィンドウ境界および各パス入口で `EasyCache` / `Spectrum` / `TeaCache` 系のステップキャッシュ状態をリセットするため、キャッシュ系パッチを `chained-ccw` と安全に併用できます。
* **Pass 2 参照除外トグル（`Strip Refs P2` / `strip_refs_pass2`、既定 `True`）**：
  * Pass 1 は通常どおり全参照（`minimax_refs`）で生成し、Pass 2（Latent Upscale）のみ `minimax_refs` を外して高解像度時の 3D Attention 計算量と VRAM を削減します（`ref_video` や複数枚の `ref_image` があり、`upscale_denoise = 0.25〜0.35` で軽く仕上げる際に有効）。
* **Conditioning ディスク永続キャッシュ（`Disk Cond Cache` / `enable_disk_cache`、既定 `True`）**：
  * CPU 退避した Ref2VA ＋ CLIP コンディショニングを `temp/h3cc_cond_cache/*.pt` へ永続保存（コンテンツハッシュ SHA-256 キー・最大 8 ファイルの LRU 自動掃除付き）。ComfyUI 再起動後や複数シーンを行き来する際の Qwen3-VL 再エンコードをスキップできます。
* **オプショナル ComfyUI-CodecOPSD ブリッジ（`CodecOPSD` / `enable_codecopsd`、`OPSD LoRA` / `codecopsd_lora`）**：
  * ライセンス整合性（本パックは **GPL-3.0**）を保つため、CodecOPSD のソースコードは **1 行も同梱していません**。実行時・UI 起動時に `GET /h3_context_chain/codecopsd_status` で公式 [`Kiteretsu77/CodecOPSD`](https://github.com/Kiteretsu77/CodecOPSD) の導入有無を動的チェックし、未導入環境では UI 項目を自動でグレーアウトします。
  * 導入済みかつ ON のときは、Pass 1 のみ公式 CodecOPSD のコンディショナーと専用 LoRA パッチを動的呼び出しし、Pass 2 は未パッチの元モデル（`minimax_refs` 除外）で安全に実行します。

### 6. v0.3.1 〜 v0.4.3 更新内容
* **v0.3.1 — `chained-ccw` モード時の CodecOPSD 自動オフ**：間引き済み参照トークンと固定オーバーラップアンカーの競合による参照再現性・プロンプト追従性の低下を防ぐため、`Fuse = chained-ccw` 選択時は CodecOPSD を UI・バックエンドの両方で自動無効化します。
* **v0.3.2 — Pass 2 VRAM ガード（25 GB 以下 GPU）＆参照動画チャンク処理**：16 GB（`73f` / `90f`）・24 GB（`90f` / `107f`）GPU で高解像度（`>= 1.2 MP`）の Pass 2 を行う際に `context_length` を自動上限キャップし、`Up Fuse = same(none)` の場合は自動で `chained-ccw` 分割へ切り替えます。あわせて `ref_video` の 64 フレームチャンク・リサイズと音声デコード解放後の `gc.collect()` を導入しています。
* **v0.3.3 — Pass 2 VRAM ガード時の Overlap 自動連動縮小**：28 秒 FHD・`175/73` 設定などで Pass 2 の `context_length` だけが `90f` に縮まり、`context_overlap = 73f` が取り残されて 36 ウィンドウに細分化されていた不具合を修正しました。`_calc_pass2_guard_overlap()` を追加し、H3 格子（`17k + 5`）上で `Overlap` を実効ウィンドウ長の約 1/3 以下（`73f -> 22f` / `90f -> 22f` / `107f -> 39f` / `124f -> 39f`）へ自動縮小します（28 秒 FHD が 24 GB GPU で **36 → 10 ウィンドウ**、16 GB GPU で **13 ウィンドウ** に収まります）。
* **v0.3.4 — Pass 2 `shift_video <= 5.0` 自動クランプ・フェーズ境界モデル解放・CCW 時間中心 Conditioning 同期**：
  * **Pass 2 `shift_video <= 5.0` 自動クランプ（`_clamp_h3_refine_shift`）**：`upscale_denoise < 0.85` の Pass 2 リファイン時、上流モデルを変更せずクローン側のみ `shift_video` を `5.0` 以下へ自動クランプし、低デノイズ時の過剰なノイズ投入・背景描き換わりを抑制します。
  * **フェーズ境界のモデル解放 ＆ 参照テンソル重複排除**：Conditioning キャッシュ MISS 時のみ Pass 1 開始前に Qwen3-VL / VAE をアンロード（キャッシュ HIT 時は DiT を保持して高速維持）し、VAE デコード前にも DiT を解放することで、共有 GPU メモリ張り付きやシステム RAM 逼迫による速度低下を防止します。CPU / ディスクキャッシュ退避時の `minimax_refs` 重複複製も解消しました。
  * **CCW の時間中心ベース Conditioning マッピング（`_select_ccw_cond_index`）**：Pass 2 VRAM ガード等で Pass 1 とウィンドウ数が異なる場合（例：4W → 11W）、単純インデックス丸めではなく時間中心位置ベースで Pass 1 タイムラインへ正確に割り当てます。
  * **`Up Fuse` 運用の目安**：16〜24 GB GPU での速度・安全完走優先は既定の `Up Fuse = same`（`chained-ccw`）、ビルの窓格子や木の枝など静止背景の継ぎ目ブレを完全に消したい本番出力では `Up Fuse = pyramid`（`FreeNoise = OFF`）を推奨します。
* **v0.3.5 — CodecOPSD V1.5 対応 ＆ `chained-ccw` 併用解禁**：
  * **最新 CodecOPSD V1.5 スキーマ対応**：同梱が増えた `FastSaveVideoCodecOPSD` や MiniMax-H3-Image 用ノードを誤検出しないよう `CodecOPSDRef2VAEncode` / `CodecOPSDLoRA` を厳密に特定し、V1.5 LoRA（`codecopsd_minimax_h3_ref2va_v1.5.safetensors`）を優先自動選択＋`lora_scope="auto"`（V1.5 は全トークン、V1.0 は参照行のみ）で呼び出します。`Ref Size`（`max` / `match`）も新設の `picture_size`（`Adjusted (CodecOPSD)` / `Official setting`）へ自動マッピングします。
  * **`chained-ccw` での CodecOPSD 併用解禁**：V1.5 の全トークン適用（`lora_scope="all"`）により整合性が向上したため、`Fuse = chained-ccw` 時の強制ブロック（UI グレーアウト）を解除しました（既定は `OFF` のまま。`ref_video` 併用時の長尺 CCW では高速化メリットが大きく、参照画像のみの CCW で顔・服装のズレが出る場合は `OFF` を推奨）。
* **v0.3.6 — ウィンドウ単位レジューム機能（トグル方式＋完走時自動削除）**：
  * **ウィンドウ完了ごとの自動チェックポイント保存（`temp/h3cc_resume/`）**：Pass 1 CCW の各ウィンドウ完了時、および Pass 1 が `chained-ccw` のときの Pass 2 CCW 各ウィンドウ完了時に CPU Latent をアトミック保存します（`Fuse != chained-ccw` のときは自動グレーアウト・無効化）。
  * **トグル式レジューム＆任意ウィンドウ巻き戻し（`Resume` / `Resume From` / `Clear`）**：通常時は `Resume = OFF`（誤爆防止）。長尺生成を途中で中断した後、残りウィンドウのプロンプトやシードを修正して `Resume` を ON にすると、確定済みウィンドウをスキップして続きから Pass 2・デコードまで完走できます（`Rewind -> P1 Wk` や `Pass 2 (Start)` への巻き戻しにも対応）。正常完走するとチェックポイントを自動削除し、`Resume` も自動で OFF へ戻ります。
* **v0.4.0 — 内蔵ライブ＆レジュームプレビュー（`Fast` / `12fps` 切替）・2 カラム `Side / Stack` UI・永続 2 層キャッシュ＆DiT 常駐高速化**：
  * **本サンプリング＋レジューム兼用インライン `PREVIEW` パネル**：`SAMPLER & UPSCALE` 直上に折りたたみ・縦リサイズ対応の専用動画＋音声プレイヤーを追加しました（`--preview-method` が `None` でも動作し、ComfyUI 標準の下部プレビュー抑止および上流 Preview Override ラッパーの重複解除に対応）。`models/vae_approx/` の `taeh3.safetensors` / `taeh3_decoder.safetensors` を自動検出し（`patch_size=2` パッチ済み時系列 `TAEHV` と 2D Flat TinyVAE の両対応、未導入時はゼロ VRAM の `Latent2RGB` へフォールバック）、音声も DiT を VRAM から追い出さない非追い出し GPU `Audio VAE` 経路（`malloc_graph` 内・約 10 ms）および Pass 2 での 0 ms キャッシュ音声スライスで同期再生します。
  * **ライブプレビュー `Fast` / `12fps` 切替スイッチ ＆ ゼロ負荷 `Hide` / `Show`**：デフォルトは最軽量の **`Fast`**（12 Latent 間引き → 24f・512px 以下、約 40〜60 ms / ステップ・ピーク VRAM 150 MB 未満）。ヘッダー右上のスイッチ 1 クリックで滑らかな **`12fps`**（最大 120f / 72 Latent の小分けチャンク処理）へ切り替えられます。`Fast`/`12fps` と `Hide`/`Show` はサンプリング中でも次のステップから即座に反映され、ミュート・音量・FPS モードは `localStorage` と `node.properties` へ保存されるため ComfyUI の実行キャッシュを壊しません。
  * **充実のプレイヤー操作＆ウィンドウ別レジューム再生**：クリック再生／一時停止、ダブルクリック／`⛶` 全画面表示、シークバー、`◀|` / `▶` / `|▶` コマ送り（`Shift` で ±5f）、音量スライダー＋ミュート、さらに待機中のレジュームプレビューではウィンドウ別ボタン（`W1`..`Wn` / `All`）からフル 24 fps・最大 1024px で確認できます。
  * **2 カラム `⇆ Side` / `⇅ Stack` レイアウト**：左にパラメータ・プレビュー・サンプラー、右にタイムライン・ウィンドウ別プロンプトを配置する 2 カラム表示を標準採用。中央スプリッターのドラッグ（`34%〜70%`・ダブルクリックでリセット）およびトップバーの 1 クリック切替に対応しています。
  * **ウィンドウ単位 2 層キャッシュ ＆ 永続保存 `ComfyUI/user/h3cc_cache/`**：コンディショニングキャッシュをプロンプト非依存の共有 Ref2VA（`refs_`、ディスクには軽量な `ref_blocks` のみ保存）とウィンドウ別 CLIP（`win_`）へ分離し、1 ウィンドウのプロンプト変更時に参照素材や他ウィンドウの再エンコードをスキップします。ディスクキャッシュ（`cond_cache/`）とレジュームチェックポイント（`resume/`）を `temp/` から永続領域 **`ComfyUI/user/h3cc_cache/`** へ移行し、`fsync` ＋アトミック置換によりクラッシュ・再起動・起動時 temp 掃除でも消失しないよう強化しました。
  * **DiT 常駐保持・選択的アンロード＆計測ログ**：Pass 1 開始前に非対象モデル（`Qwen3-VL` / `VAE`）を確実にアンロードする一方、Pass 1 → Pass 2 で同一ベースモデルを使う場合は DiT を VRAM に保持（`keep_model_loaded=True`）して再ロードロスを解消。`strip_refs_pass2=True` 時の Pass 2 VRAM ガード上限も見直し（24 GB GPU で 5 秒 124f FHD を 1 ウィンドウ完走可能）、中断例外のクリーン処理とフェーズ別実行時間ログ（`Cond | Pass1 | Pass2 | VAE | Deflicker | Total`）を追加しました。
* **v0.4.1 — スタンドアロン版 `chained-ccw` のパック済みプレビューコールバック＆2 ウィンドウ目マスクデバイス修正**：
  * **ウィンドウ形状対応プレビューコールバック（`_ccw_window_callback`）**：ComfyUI 0.49+/0.50+ の `CFGGuider.sample()` がフル尺 `latent_shapes` を閉じ込めたプレビュー用クロージャを生成するため、`ComfyUI-H3-Context-Chain (Standalone)` の 1 ステップ目で `unpack_latents` が形状不一致で落ちていた不具合を修正しました。パック済み AV Latent 実行時は現在のウィンドウ形状 `win_shapes` で安全に展開するコールバックへ差し替えます。
  * **ウィンドウ用 `denoise_mask` のデバイス自動転送（`_move_mask_to_device`）**：入力 Latent が CPU 上にある環境で、2 ウィンドウ目以降に生成されるオーバーラップ用 `denoise_mask` が CPU に残って `cuda:0` / `cpu` 不一致エラーになる不具合を修正しました。通常 `Tensor`・未パック `NestedTensor` の双方を `model_patcher.load_device` へ転送してからサンプラーへ渡します。
* **v0.4.2 — レジューム時の確定済みウィンドウ・コンディショニング自動スキップ**：
  * **レジューム判定の前倒しによる不要ウィンドウのエンコード省略**：Pass 1 / Pass 2 の再開位置（`skip_pass1` / `p1_resume_idx` / `p2_resume_idx`）をコンディショニング実行前に確定し、確定済みで不要なウィンドウの CLIP / CodecOPSD エンコードを完全スキップします（例：8 ウィンドウ中 5/8 から再開＋`Latent Upscale = OFF` 時は W1〜W4 をスキップ、Pass 2 の 6/8 から再開時は W1〜W5 をスキップ、`pass1_done`＋`Latent Upscale = OFF` 時はコンディショニングを 100% スキップして VAE デコードへ直行）。
  * **Pass 2 再開時の Ref2VA VAE エンコード＆Driven 音声エンコード省略**：`strip_refs_pass2 = True` で Pass 2 から再開する際は `vae_video` / `vae_audio` による Ref2VA エンコードを完全省略（残りウィンドウがキャッシュミスした場合のみ軽量な Qwen 用 `ref_items` のみ構築）し、Pass 1 スキップ時は不要な `ref_audio_1`（driven）再エンコードも省きます。残りウィンドウ間で同一プロンプトがある場合は従来どおりキャッシュ重複排除で 1 回のみエンコードします。
* **v0.4.3 — コンテキストウィンドウ自動フィット（`Fit Win` / `Fit Dur`）再計算バグ修正**：
  * **ウィンドウ数上限の動的化 ＆ 安全な `Ctx Len` / `Overlap` 範囲制限**：`computeFitOptions()` 内の固定上限 `winCount <= 16` により長尺（58 秒超）で Fit ボタンが消えたり、`192f/90f`（VRAM 超過）や `107f/5f`（極小オーバーラップ）といった異常な候補が出ていた不具合を修正しました。上限を現在のウィンドウ数に応じて動的拡張し、`Overlap` を `Ctx Len` の 50% 未満（`22f〜56f`）・`Ctx Len` を安全な `73f〜158f` 範囲に制限しつつ、基準 `124f` へのフォールバック探索を追加しています。
  * **`Fit Dur` チップの追加・レイアウトキー修正・`Enter` 即時確定**：現在の `Ctx Len` / `Overlap` を保ったまま最寄りの 0 引き戻し秒数へ合わせる `Fit Dur` ボタンを `Fit Win` と併設し、引き戻しが発生する全ケースで確実に Fit ボタンが表示されるようにしました。あわせて Pass 2 分割時のキャッシュキーへ `baseLayout.pullbackLat` を追加し、数値欄での `Enter` キー即時確定にも対応しています。

---

## 同梱ワークフロー

* `workflows/ComfyUI-H3-Context-Chain.json`：オールインワン版サンプルワークフロー
* `workflows/ComfyUI-H3-Context-Chain_Standalone.json`：スタンドアロン版（ネイティブノード連携）サンプルワークフロー

---

## インストール方法

### 方法 1：Comfy CLI / Comfy Registry
```bash
comfy node registry-install comfyui-h3-context-chain
```

### 方法 2：Git Clone（手動）
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/javawock7618/ComfyUI-H3-Context-Chain.git
```

導入後、ComfyUI を再起動し、ブラウザを強制リロード（`Ctrl + F5`）してください。

---

## 補足

このカスタムノードパックは **Gemini** を使用して作成しました。

## ライセンス

GNU General Public License v3.0 (GPL-3.0) — 詳細は [LICENSE](LICENSE) をご覧ください。
