# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603248
Link fork GitHub: https://github.com/HieuGit05/K5-L2B-Lab-Day18-DangTrungHieu-2A202603248-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Kaggle Notebook, GPU (ultralytics báo thiết bị 0). Rà nhãn và kiểm bài trên máy cá nhân.

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Lệnh `labels` cho kết quả như sau. Tập `test_real` (24 ảnh): giữ nguyên 143 box, chỉnh 0, thêm 1, xóa 0, còn 111 car và 33 person. Tập train (30 ảnh): giữ nguyên 149 box, chỉnh 0, thêm 2, xóa 28, còn 139 car và 12 person.

Ở tập test, YOLO26x chủ yếu chỉ bỏ sót: tôi thêm một box ở `r011.jpg` (một người bị bỏ sót, số person của ảnh từ 4 lên 5) và một box ở `r029.jpg` (ảnh từ 5 lên 6 box). Ở tập train, phần lớn lượt xóa là box `car` thừa: các ảnh `r047.jpg`, `r050.jpg`, `r054.jpg`, `r056.jpg`, `r061.jpg`, `r062.jpg`, `r064.jpg`, `r066.jpg`, `r067.jpg` và `r068.jpg` đều mất 2 box mỗi ảnh, số person gần như không đổi. Ảnh `r053.jpg` có thêm một person, và `r057.jpg` có thêm một box. Quy tắc tôi áp dụng là bỏ vật nhỏ hơn khoảng 12×12 pixel, xe buýt và người đi xe, và giữ box sát phần nhìn thấy.

Trường hợp khó quyết định là `r058.jpg`: gần ngã tư có nhóm người đi bộ ở xa, đứng sát nhau và một phần bị xe che, nên khó tách từng người, tôi chỉ giữ những box nhìn rõ. Ảnh này sau đó cũng xuất hiện trong `results/thu4_batch.jpg` (bản `r058_c1.jpg`) với box person vẫn khớp người thật. Một ảnh khác cần cân nhắc là `r049.jpg`, nơi hai người đứng sát lề đường cạnh một chiếc xe trắng.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 62.5

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 51.3 | 61.2 | 41.4 | 77.2 |
| synth_only | 33.0 | 37.3 | 28.7 | 95.5 |

Mô hình chỉ học từ ảnh mô phỏng (`synth_only`) đạt AP50 95.5 trên ảnh mô phỏng nhưng chỉ 33.0 trên ảnh thật, chênh 62.5 điểm. Mô hình học từ 30 ảnh thật (`real_only`) đạt 51.3 trên ảnh thật, tức tốt hơn `synth_only` 18.3 điểm dù chỉ có 30 ảnh so với 448. Recall của `synth_only` chỉ 24.3 trong khi precision là 83.3: mô hình hiếm khi báo sai nhưng bỏ sót rất nhiều.

Trong `results/synth_only_misses.jpg`, ảnh `r020.jpg` (có biển "E Charleston") cho thấy rõ lỗi này. Mô hình chỉ tìm được vài xe lớn ở gần (khung xanh) và một người đi bộ, còn gần như toàn bộ hàng xe nhỏ đậu ở xa dọc đường bị bỏ sót (khung đỏ). Các ảnh khác trong cùng hình, như xe tải trắng và hàng xe đậu ở bìa trái ảnh đầu tiên, cũng bị bỏ sót tương tự. Khác biệt chính mà tôi thấy: ảnh thật là đường phố đông xe đậu sát nhau, xe ở xa chỉ vài chục pixel, nắng gắt, bóng cây đậm và nhiều vật cản che khuất. Ảnh mô phỏng (xem `m025.jpg`, `train-s-03-0005.jpg` trong `results/thu4_batch.jpg`) có ánh sáng sạch, texture kiểu đồ họa, ít xe nhỏ ở xa và nhiều cảnh đô thị CARLA không giống đường thật.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tôi chạy bốn lượt, đều với seed 0, 400 iterations, imgsz 480, freeze 10, so với mốc `real_only` (AP50 51.3). Ảnh mô phỏng được lấy ngẫu nhiên theo seed từ 448 ảnh, chưa lọc theo ngày/đêm, mưa hay sương và chưa dùng `synth.exclude`.

**thu1: 30 ảnh thật + 200 synth.** Giả thuyết là thêm ảnh mô phỏng sẽ giúp phát hiện trên ảnh thật. Kết quả: AP50 thật 62.3 (car 67.7, person 56.9), tăng 11.0 điểm so với `real_only`. Giả thuyết đúng, nên lượt sau tôi thử giảm số synth để xem mức nào là đủ.

**thu2: 30 ảnh thật + 100 synth.** Giả thuyết là synth quá nhiều có thể lấn át ảnh thật. Kết quả: AP50 thật 58.9, thấp hơn `thu1` 3.4 điểm. Giả thuyết **không đúng**: với dữ liệu này, nhiều synth hơn thì tốt hơn. Đáng ra lượt sau nên dùng 200 ảnh, nhưng tôi vẫn giữ 100 ảnh làm nền để cô lập tác động của từng phép biến đổi và so được với `thu2`.

**thu3: thu2 + lật ngang (`fliplr` 0.5), augmentation đơn giản.** Giả thuyết là lật ngang tăng đa dạng hình học. Kết quả: AP50 thật 56.3, **giảm** 2.6 điểm so với `thu2`, nên phép này có hại. Một lý do có thể là cảnh lái xe có hướng cố định, xe thường ở bên phải đường, nên cảnh bị lật không còn thực tế. Tôi bỏ `fliplr` ở các lượt đề xuất sau (nhưng `thu4` vẫn mang nó, xem giới hạn ở mục 4).

**thu4: thu3 + dán vật thể (`paste_car` 3, `paste_person` 2, `copies` 1, chỉ áp dụng cho ảnh thật train), augmentation nâng cao.** Giả thuyết là dán thêm xe và người cắt từ simulator vào ảnh thật sẽ tăng số vật thể nhỏ cho mô hình học. Lượt này tạo thêm 30 ảnh (30+100+30) và cho AP50 thật 66.0 (car 65.6, person 66.4), là kết quả tốt nhất, tăng 14.7 điểm so với `real_only` và 9.7 so với `thu3`. Mức tăng ở person lớn nhất (từ 49.4 ở `thu3` lên 66.4).

Soát ảnh sau biến đổi: trong `results/thu4_augmented.jpg`, xe và người được dán ở kích thước nhỏ và có box khớp, nhưng vài vật dán trông lệch ánh sáng so với nền (xe đỏ ở ảnh đầu viền hơi mờ và nằm ở vị trí hơi lạ gần lề cỏ, người dán ở ảnh thứ ba đứng lệch phía bên phải). Trong `results/thu4_batch.jpg`, các ảnh thật như `r058_c1.jpg`, `r071.jpg` và `r052.jpg` vẫn có box đúng với vật thể. Tuy vậy ảnh `m025.jpg` và `train-s-03-0020.jpg` có một box person nằm ngay giữa thân xe buýt, vật thể gần như không nhìn rõ, đây là nhãn nhiễu từ ảnh mô phỏng mà một bước lọc synth có thể loại bỏ. Tôi chưa chạy lượt lọc này, đó là việc tiếp theo nếu còn thời gian.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 51.3 | 61.2 | 41.4 | 50.0 | 75.8 | 77.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.0 | 37.3 | 28.7 | 24.3 | 83.3 | 95.5 |
| thu4 | 30+100+30 | 400 | 480 | 10 | 66.0 | 65.6 | 66.4 | 56.9 | 75.2 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 62.3 | 67.7 | 56.9 | 50.7 | 81.1 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 58.9 | 65.1 | 52.8 | 52.8 | 80.0 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 56.3 | 63.2 | 49.4 | 50.7 | 77.7 | 98.0 |

Cấu hình đã chọn là **thu4** (30 ảnh thật + 100 synth + 30 ảnh dán vật thể, có `fliplr` 0.5), AP50 thật 66.0, cao hơn `real_only` 14.7 điểm (51.3 lên 66.0). Mọi cấu hình trộn synth đều tốt hơn `real_only`: `thu1` +11.0, `thu2` +7.6, `thu3` +5.0. Hai kết luận chính: thêm ảnh mô phỏng giúp thu hẹp domain gap, và nhiều ảnh hơn (200 so với 100) tốt hơn, còn dán vật thể có ích nhưng lật ngang thì có hại.

Giới hạn của bằng chứng: tôi chọn cấu hình bằng cách so nhiều lượt trên cùng 24 ảnh thật, nên con số tốt nhất có thể đã được chọn nhờ may mắn trên tập nhỏ này, và mức cao thật trên dữ liệu mới có thể thấp hơn. Chênh vài điểm giữa các lượt (như `thu2` và `thu3`) có thể chỉ là nhiễu, vì mỗi lượt chỉ chạy một lần với seed 0. Ngoài ra `thu4` đổi hai thứ so với `thu2` (thêm `fliplr` và dán vật thể), nên phần lợi do riêng việc dán vật thể chưa được tách riêng và có thể còn lớn hơn mức +9.7 so với `thu3`. Tôi cũng chưa thử 200 synth kết hợp với dán vật thể và chưa lọc ảnh synth, nên cấu hình tốt nhất có thể vẫn chưa được tìm ra. AP50 synth gần 100 ở các lượt nên không dùng được để phân biệt chúng.
