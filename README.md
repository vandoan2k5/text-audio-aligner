training explain
Giải thích các chỉ số training
Chỉ số	Giá trị	Ý nghĩa
token	10.96	Cross-entropy loss giữa predicted audio tokens và ground truth. Giá trị lý tưởng = ln(65536) ≈ 11.09 (random prediction). Gần 11 = model chưa học được nhiều, đang ở giai đoạn rất sớm (step 189).
ave_token	11.00	Trung bình lũy kế của token loss từ đầu training.
dur	0.52	Duration loss (L1 loss) giữa predicted duration và target duration. Càng thấp = model dự đoán số frame audio cho mỗi text token càng chính xác. Khá thấp rồi.
ave_dur	0.85	Trung bình lũy kế của duration loss.
guided_attn	0.58	Guided attention loss - buộc attention matrix phải gần đường chéo (monotonic alignment). Càng thấp = alignment text→audio càng tốt. 0.58 là khá thấp, model đang học alignment tốt.
ave_guided_attn	0.55	Trung bình lũy kế của guided attention loss.
loss	12.06	Tổng loss = token_loss + dur_loss + guided_attn_loss.
aveloss	12.40	Trung bình lũy kế của tổng loss. Đang giảm dần - training đang tiến triển tốt.
step	189	Số batch đã train. Với 2186 batch/epoch, mới được ~8.6% epoch đầu.
Tóm tắt: Model mới training 189 bước. Token loss gần giá trị random (11.09) nghĩa là model chưa biết dự đoán audio token chính xác, nhưng duration loss và guided attention loss đều thấp → alignment text-audio đang học tốt. Đây là hành vi bình thường vì预测 65536 classes khó hơn nhiều so với predict mel 80-dim.