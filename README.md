# Python client cho ComfyUI LTX-2.5 và Qwen Image 2.1

Chạy workflow `2.5_T2V_I2V_Two_Stage_Distilled.json` qua HTTP API. Có I2V/T2V/A2V, upload ảnh và audio, kiểm tra node/model, chỉnh prompt/thời lượng/seed/kích thước, theo dõi history và tải video. Hai giai đoạn sampling, latent upscaler và nhánh âm thanh được giữ lại. File workflow gốc không bị sửa.

## Cài đặt

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Cần ComfyUI có đủ custom node và model của workflow. Mặc định URL là `http://127.0.0.1:8888`; đổi bằng `--url` hoặc biến môi trường `COMFY_URL`. Nếu server yêu cầu bearer token, đặt `COMFY_API_TOKEN` trong môi trường. `ffmpeg` cần có trong PATH khi dùng `--exact-duration`.

## Lệnh nhanh với Makefile

```bash
make help                       # Danh sách shortcut
make install                    # Tạo .venv và cài dependencies
make smoke                      # I2V 5 giây, INT8, đầu ra 576×1024
make i2v IMAGE=inputs/reference.png SEED=123
make t2v                        # Dùng inputs/prompt_t2v.txt
make t2v PROMPT="A calm ocean at sunset, gentle waves, natural ocean sounds."
make check                      # Kiểm tra node/model, không render
make check MODE=t2v
make dry-run                    # Xuất graph, không liên hệ server
make test
make resume PROMPT_ID=... OUTPUT_DIR=outputs/recovered
```

Makefile mặc định dùng INT8, 5 giây, 24 fps, kích thước giai đoạn đầu 288×512 và cắt video về thời lượng yêu cầu (`EXACT=1`). Tự dùng `.venv/bin/python` nếu có, hoặc `python3`. Có thể đổi `PYTHON=/path/to/python`.

```bash
make i2v SECONDS=10 WIDTH=384 HEIGHT=640 EXACT=0
make i2v PROMPT_FILE=inputs/prompt_5s.txt OUTPUT_DIR=outputs/custom
make check URL=http://127.0.0.1:8888
# Dùng model BF16 gốc và độ phân giải gốc:
make i2v UNET= CLIP= WIDTH=576 HEIGHT=1024
```

`make smoke` dùng ảnh và prompt có sẵn; tạo ảnh AI mới được thực hiện riêng. Với thời lượng khác, hãy đổi prompt/câu thoại cho phù hợp. Bỏ `OUTPUT_DIR` để mỗi lần chạy tạo thư mục kết quả riêng.

## Chạy lại bản thử 5 giây

```bash
python comfy_client.py \
  --url http://127.0.0.1:8888 \
  --image inputs/reference.png \
  --prompt-file inputs/prompt_5s.txt \
  --seconds 5 --fps 24 \
  --width 288 --height 512 \
  --seed 42 --exact-duration \
  --unet ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors \
  --clip gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors
```

`width`/`height` là kích thước giai đoạn đầu, phải chia hết cho 32. Giai đoạn hai upscale 2x, nên lệnh trên xuất 576×1024. Bỏ `--unet` và `--clip` để dùng BF16 như workflow gốc; mặc định kích thước giai đoạn đầu là 576×1024, đầu ra 1152×2048, cần nhiều tài nguyên hơn. Resize ảnh tham chiếu được chỉnh theo cạnh dài đầu ra 2x để khớp kích thước render.

Ảnh `inputs/reference.png` được tạo bằng công cụ imagegen tích hợp, là một nhân vật hư cấu trưởng thành. Prompt tạo ảnh nằm ở `inputs/reference_image_prompt.txt`. Prompt video có câu thoại ngắn: “Xin chào, mình là Linh An. Rất vui được gặp bạn!” Nhánh nâng cấp prompt của workflow được tắt để giữ nguyên nội dung prompt. Khả năng đọc đúng tiếng Việt phụ thuộc model; kiểm tra codec/âm lượng không xác nhận độ chính xác câu thoại.

Công thức frame của workflow là `1 + floor(fps * seconds / 8) * 8`. Với 5 giây, 24 fps, model render 121 frame (~5,042 giây). `--exact-duration` dùng FFmpeg mã hóa/cắt bản tải về còn 5 giây, giữ bản gốc. Đây là thao tác cắt, không kéo dài clip nếu công thức tạo ít frame hơn thời lượng yêu cầu.

## Audio → Video (A2V) với ElevenLabs sample

Client tự chọn `LTX-2.5_A2V_Two_Stage_Distilled.json` khi dùng `--mode a2v`. Workflow này nhận **ảnh tham chiếu + audio + prompt**, giữ audio latent bằng mask bằng 0 ở cả hai giai đoạn, rồi ghép audio đã cắt vào video. Không sinh lại lời nói. File workflow gốc được giữ nguyên, bao gồm video VAE conv và sampler của bản A2V.

```bash
make smoke-a2v                   # Thử 5 giây; tự tải sample nếu chưa có
make a2v                         # Dùng ảnh/audio/prompt có sẵn
make sample-audio                # Tải lại sample ElevenLabs
make check MODE=a2v              # Kiểm tra node/model, không render
make dry-run MODE=a2v            # Xuất graph A2V, không liên hệ server
make a2v AUDIO=/path/to/voice.wav IMAGE=/path/to/reference.png
make a2v AUDIO_START=2 SECONDS=5 SEED=123
make a2v PROMPT_FILE=inputs/prompt_a2v.txt OUTPUT_DIR=outputs/a2v_custom
```

Audio mẫu là public voice preview **Vy Thao - Warm & Natural Vietnamese**, giọng nữ miền Bắc, voice ID `0BOjqoITKBwJEluPzW3R`, được tìm bằng ElevenLabs plugin. File `inputs/elevenlabs_sample.mp3` dài khoảng 8,359 giây. Bản thử dùng 5 giây đầu nên có thể kết thúc giữa câu. Script `scripts/fetch_elevenlabs_sample.py` chỉ tải preview, không gọi TTS và không cần API key. Nguồn URL và SHA-256 được lưu ở `inputs/elevenlabs_sample.source.json`; URL có thể thay đổi phía nhà cung cấp.

Ví dụ gọi Python trực tiếp:

```bash
python comfy_client.py --mode a2v \
  --image inputs/reference.png --audio inputs/elevenlabs_sample.mp3 \
  --prompt-file inputs/prompt_a2v.txt \
  --audio-start 0 --seconds 5 --fps 24 \
  --width 288 --height 512 --seed 42 --exact-duration
```

A2V cần `ffprobe` để kiểm tra audio trước khi upload/render. Client từ chối audio không có stream âm thanh, offset âm hoặc đoạn yêu cầu vượt độ dài file. `AUDIO_START` tính bằng giây; `SECONDS` là độ dài đoạn được dùng. Khi truyền `--workflow` thủ công, phải chọn đúng workflow tương ứng với mode.

Đã kiểm thử thực tế trên server `http://127.0.0.1:8888`:

- Prompt ID: `793474b2-330a-4ea8-8ef3-3e3e2800a0e2`; server báo `success`, chạy khoảng 21,087 giây khi model đã được nạp từ lần trước.
- Video: `outputs/a2v_test_5s/01_a2v_test_5s_00001__exact.mp4`.
- FFprobe: H.264, 576×1024, 24 fps, 120 frame, đúng 5,000 giây; audio AAC đúng 5,000 giây.
- Tương quan waveform giữa 5 giây sample và audio đầu ra: khoảng 0,9937 sau khi decode về mono 16 kHz. Đây là kiểm tra giữ âm thanh, không phải phép đo chất lượng đồng bộ môi.
- Khung hình mẫu: `outputs/a2v_test_5s/contact_sheet.jpg`; kết quả kiểm tra: `outputs/a2v_test_5s/verification.json`.
- 11 unit test thành công, gồm kiểm tra nhánh audio ở cả hai giai đoạn, mux audio gốc, input thiếu/ngắn và hồi quy I2V/T2V.

## Các cách dùng khác

```bash
# Kiểm tra node và model trên server, không submit hoặc upload.
python comfy_client.py --check

# Xuất graph đã chỉnh mà không liên hệ server.
python comfy_client.py --dry-run --output-dir outputs/dry_run

# T2V không cần ảnh; nên truyền prompt phù hợp cảnh muốn tạo.
python comfy_client.py --mode t2v \
  --prompt 'A locked-off view of a quiet lake at sunrise, gentle ripples, soft birdsong.' \
  --seconds 5 --width 288 --height 512

# Đổi ảnh và prompt.
python comfy_client.py --image /path/to/image.png --prompt-file /path/to/prompt.txt

# Tiếp tục chờ/tải tác vụ đã submit; không tạo tác vụ mới.
python comfy_client.py --resume PROMPT_ID --output-dir outputs/recovered \
  --seconds 5 --exact-duration

# Kiểm tra client.
python -m unittest discover -s tests -v
```

Mỗi lần chạy mặc định tạo một thư mục riêng trong `outputs/`, gồm `workflow_api.json`, `submission.json`, `history.json`, video gốc, video `_exact.mp4` (nếu chọn) và `result.json`. Không tự submit lại khi request gặp lỗi để tránh tạo tác vụ trùng. Timeout/Ctrl+C chỉ dừng chờ ở client; tác vụ server tiếp tục và có thể lấy lại bằng `--resume`. Khi resume, truyền lại `--seconds` nếu cần cắt khác 5 giây.

## Test upscale RelayVSR x4

Dùng workflow `utility_relayvsr_video_x4_upscale.json` với video Linh An phiên bản ảnh blazer mới. Script nối node `Video Slice` (đang rời trong file gốc) vào trước `GetVideoComponents`, nên cả hình lẫn âm thanh đều dùng đúng đoạn được chọn. Workflow gốc không bị sửa.

```bash
make check-upscale
make upscale                                      # Mặc định: giây 2 đến 3 của video mới
make upscale VIDEO=/path/to/video.mp4 UPSCALE_START=5 UPSCALE_SECONDS=1
make upscale DETAIL=0.8 OUTPUT_DIR=outputs/upscale_custom
# Toàn bộ video Linh An 38 giây, chia đoạn 1 giây:
make upscale UPSCALE_START=0 UPSCALE_SECONDS=38 CHUNK_SECONDS=1 \
  OUTPUT_DIR=outputs/relayvsr_linh_an_v2_full_chunked
# Chạy lại đúng lệnh trên để tiếp tục nếu client bị ngắt.
python scripts/upscale_video.py --dry-run
python scripts/upscale_video.py --resume PROMPT_ID --output-dir outputs/recovered_upscale
```

Mặc định test một đoạn 1 giây. Khi `UPSCALE_SECONDS` lớn hơn `CHUNK_SECONDS` (mặc định 1), client tự chia thành các job tuần tự, thêm 3 frame ngữ cảnh ở mỗi đầu, cắt phần chồng trước khi encode, giải phóng cache giữa các job và ghép hình với audio lấy một lần từ nguồn. Không nạp cả video dài vào một job. Kích thước đầu ra là 4 lần mỗi chiều; bản export 1080×1920 thành 4320×7680. Nguồn này đã có phụ đề, nên chữ cũng đi qua model upscale. `DETAIL` từ 0 đến 1 điều chỉnh mức chi tiết decoder thêm vào; mặc định 1 theo workflow.

Lỗi OOM khi chạy cả 38 giây trong một job đã được xác nhận ở `KSampler` (GPU cấp phát 22,26 GiB và thiếu khoảng 570 MiB). Luồng mới giữ số frame của mỗi job nhỏ; mặc định tối đa 30 frame gồm ngữ cảnh ở 24 fps. Chỉ số frame nguồn dùng để chia/ghép nên không bị lặp hoặc mất frame ở ranh giới. Mỗi chunk lưu submission, history và kết quả riêng; khi tiếp tục bằng cùng `OUTPUT_DIR`, các chunk hoàn thành được bỏ qua và tác vụ đang có được tiếp tục chờ. Không chạy hai client đồng thời vào cùng thư mục kết quả.

Tùy chọn `--resume PROMPT_ID` dành cho tác vụ đơn. Với video chia đoạn, dùng lại lệnh và `OUTPUT_DIR` ban đầu. File `chunk_plan.json` ràng buộc nguồn, khoảng thời gian và thiết lập để tránh ghép nhầm lần chạy khác. Với đầu vào VFR, cần chuyển sang CFR trước; luồng này kiểm tra fps và chỉ nhận khoảng thời gian khớp frame.

Đã chạy thành công bản đầy đủ 38 giây bằng 38 job tuần tự: `outputs/relayvsr_linh_an_v2_full_chunked/relayvsr_x4_full.mp4`. FFprobe xác nhận 4320×7680, 24 fps, 912 frame, video và audio đều 38 giây; dung lượng khoảng 296 MiB. Tương quan tín hiệu audio nguồn/đầu ra khoảng 0,9999985. Có 15 unit test, bao gồm kiểm tra phủ đủ frame, cắt phần chồng và không ghép audio riêng từng chunk.

Đã test đoạn 2–3 giây của `outputs/linh_an_ta_xua_v2/linh_an_ta_xua_tiktok.mp4`:

- Prompt ID: `0e4d4deb-350f-4f50-ab1e-fc379591fc16`; server báo thành công, khoảng 28,59 giây.
- Video: `outputs/relayvsr_linh_an_v2_test/01_relayvsr_linh_an_v2_test_00001_.mp4`.
- Kết quả: 4320×7680, 24 fps, 24 frame, 1 giây, H.264 + AAC.
- So sánh cùng vị trí/cùng thời điểm: `outputs/relayvsr_linh_an_v2_test/comparison_face.jpg`.
- Graph đã submit, history và kiểm tra thông số nằm trong cùng thư mục kết quả.
- Script chỉ tải output từ SaveVideo, tránh nhầm preview video đầu vào của LoadVideo là kết quả upscale.

## Kết quả kiểm thử thực tế

- Server: ComfyUI 0.47.0, RTX 4090 24 GB, chế độ lowvram.
- Prompt ID: `8c561a49-3a54-4660-9aea-5ffe876fb7a2`.
- Chạy I2V đủ hai giai đoạn bằng transformer và encoder INT8, seed 42.
- Server báo `success`, thời gian thực thi khoảng 47,8 giây.
- Video: `outputs/test_5s/01_test_5s_00001__exact.mp4`.
- FFprobe: H.264, 576×1024, 24 fps, 120 frame, 5,000 giây; AAC stereo 48 kHz, 5,000 giây.
- Âm thanh có tín hiệu: mean -20,7 dB, peak -1,1 dB.
- Khung hình mẫu: `outputs/test_5s/contact_sheet.jpg`.
- 8 unit test thành công; preflight I2V và T2V thành công. T2V chưa chạy render thực tế.


## Qwen Image 2.1: chỉnh sửa ảnh

Script `scripts/edit_image.py` chạy workflow `image_qwen_image_2_1_image_edit.json`, giữ nguyên file gốc. Hỗ trợ một ảnh đầu vào hoặc thêm ảnh tham chiếu thứ hai, prompt/file prompt, negative prompt, seed, steps, CFG, model override, check, dry-run và resume. Mặc định 25 steps, CFG 1, Euler/simple, seed 42; prompt mẫu đổi áo sang đỏ.

```bash
make check-edit
make edit-image IMAGE=inputs/reference.png QWEN_RESOLUTION=512
make edit-image IMAGE=inputs/reference.png REFERENCE=inputs/linh_an_blazer_reference.png \
  QWEN_PROMPT='Use <image1> as the canvas. Transfer the blazer outfit from <image2> to the person in <image1>. Preserve the face, pose and background.' \
  QWEN_RESOLUTION=512
make dry-run-edit OUTPUT_DIR=outputs/qwen_dry_run

python3 scripts/edit_image.py --image inputs/reference.png \
  --prompt 'Change the shirt to a vivid red shirt. Preserve the face, pose and background.' \
  --resolution 512 --seed 42 --output-dir outputs/my_edit
python3 scripts/edit_image.py --image /path/person.png --reference /path/clothing.png \
  --prompt-file /path/edit.txt --resolution 1024
python3 scripts/edit_image.py --resume PROMPT_ID --output-dir outputs/recovered_edit
```

`--resolution` điều chỉnh độ phân giải ảnh tham chiếu mà encoder dùng, giữ tỷ lệ và làm tròn theo bội số 32. Mặc định 0 dùng kích thước ảnh nguồn; latent đầu ra lấy theo ảnh thứ nhất. Có thể truyền cả `--width` và `--height` (bội số 32) để chọn kích thước đầu ra riêng. Makefile dùng `QWEN_RESOLUTION`, `QWEN_STEPS`, `QWEN_PROMPT` cho Qwen, độc lập với tham số video.

Prompt enhancer mặc định tắt như flow gốc. Thêm `--enhance` để dùng Qwen prompt enhancer của flow; nhánh này cần model CLIP phụ và chưa nằm trong test render thực tế bên dưới. Nhánh enhancer tắt và node so sánh ảnh được loại khỏi graph gửi server để tránh kiểm tra ảnh cũ hoặc nạp model không sử dụng. Khi dùng hai ảnh, nên ghi rõ vai trò `<image1>` (ảnh cần sửa) và `<image2>` (ảnh tham chiếu) trong prompt.

Mỗi lần chạy lưu `workflow_api.json`, `submission.json`, `history.json`, PNG và `result.json` trong thư mục kết quả. Timeout/Ctrl+C dừng chờ ở client; server vẫn chạy, có thể tiếp tục bằng `--resume`. `--check` chỉ kiểm tra node/model, không upload hoặc render; `--dry-run` xuất graph cục bộ.

Đã test thông luồng trên `http://127.0.0.1:8888`, 25 steps, resolution 512, PNG 384×672:

- Một ảnh, đổi áo sang đỏ: server `success`, prompt ID `dc957f77-b7d0-43db-8a02-47b442165453`; ảnh `outputs/qwen_edit_e2e/01_qwen_edit_e2e_00001.png`.
- Hai ảnh, chuyển blazer từ ảnh tham chiếu: server `success`, prompt ID `cbbba26b-6a3c-4a6d-9e6e-ff54454cb7f7`; ảnh `outputs/qwen_edit_two_images_e2e/01_qwen_edit_two_images_e2e_00001.png`. Blazer đã được chuyển nhưng model cũng thay đổi tư thế tay và thêm vật thể từ ảnh tham chiếu; việc giữ nguyên các chi tiết ngoài trang phục chưa hoàn hảo.
- Đã chạy lại `--resume` để kiểm tra chờ/tải tác vụ cũ. Hai thư mục có `verification.json` ghi kích thước PNG và SHA-256. Đã xem trực tiếp cả hai ảnh kết quả.
- Toàn bộ 20 unit test pass, gồm 5 test mới cho graph Qwen, hai ảnh, enhancer, validation và tải ảnh. Check model/node và Makefile dry-run cũng pass.

## Character sheet từ một ảnh (Linh An)

Mỗi góc nhìn được render bằng Qwen Image 2.1 từ **cùng ảnh gốc**, không nối tiếp ảnh sinh trước. Preset `core` gồm 12 ảnh (5 góc mặt, 4 biểu cảm, 1 bán thân, 2 toàn thân); `full` gồm 18 ảnh. Các ảnh là ứng viên tham chiếu, cần duyệt danh tính/thân hình thủ công; một ảnh gốc không xác định được chính xác các góc khuất hoặc toàn thân.

```bash
make install
make check-character
make character-sheet CHARACTER_VIEWS='front profile_left profile_right'
make character-sheet
make character-sheet CHARACTER_PRESET=full
# Hoặc chạy trực tiếp với ảnh khác:
python scripts/character_sheet.py --image inputs/reference.png --preset full \
  --resolution 512 --width 512 --height 768 --output-dir outputs/linh_an_character
```

Mặc định dùng `inputs/reference.png`, Qwen 25 steps, encoder 512, ảnh đầu ra 512×768, seed 42 (+ chỉ số view), chạy từng job. `make dry-run-character` chỉ xuất JSON; `make check-character` kiểm tra node/model không upload/render. Tùy chỉnh `CHARACTER_WIDTH=768 CHARACTER_HEIGHT=1024 CHARACTER_RESOLUTION=768` nếu GPU đủ VRAM. Chạy lại cùng lệnh và thư mục để bỏ qua PNG đã kiểm tra checksum, hoặc chờ job đã submit; có thể mở rộng từ core sang full hoặc chọn subset. Nếu thay ảnh, seed, model, kích thước hoặc workflow, dùng thư mục mới. Job đã thất bại cần thư mục mới để thử lại; không chạy đồng thời hai client trên cùng thư mục. Không có tự động xác nhận nhận diện hoặc tự retry OOM.

Output: `source.png` (hoặc jpg/webp), `views/<view>/reference.png`, `character_sheet.png` (contact sheet có nhãn), `character.json` (đường dẫn tương đối, checksum, prompt ID và trạng thái candidate), `run.json`, workflow/submission/history/result của từng góc. Dùng từng PNG riêng làm input A2V/I2V sau khi duyệt. Không cần ghép collage cho model.
