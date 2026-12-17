# การทบทวนวรรณกรรมด้าน Continual Learning, Experience Replay และการคัดเลือกตัวอย่างประวัติศาสตร์ พร้อมแผนการปรับปรุงโครงร่างวิจัย (Cross-Track Synthesis)

รายงานฉบับนี้สังเคราะห์วรรณกรรมระดับนานาชาติ (เน้นงานตีพิมพ์ปี 2025–2026 ควบคู่กับงานรากฐานปี 2019–2024) ในหัวข้อการเรียนรู้แบบต่อเนื่อง (Continual Learning; CL), การทบทวนประสบการณ์ (Experience Replay; ER) และการคัดเลือกตัวอย่างประวัติศาสตร์ (Historical Sample Selection) สำหรับการพยากรณ์อนุกรมเวลาทางการเงิน (Financial Time-Series Forecasting; Financial TSF) จากนั้นจึงบูรณาการผลการศึกษาจาก **Round 1 (Concept Drift & ADWIN)**, **Round 2 (Deep Learning Models)** และ **Round 3 (CL & ER)** เข้ากับข้อเสนอแนะของอาจารย์ที่ปรึกษา (`proposal-feedback.md`) เพื่อวางพิมพ์เขียวการปรับปรุงบทนำ (Introduction) และงานวิจัยที่เกี่ยวข้อง (Related Work) สำหรับกรอบแนวคิด **Context-Aligned Regime Experience Replay (CAR-ER)**

---

## ส่วนที่ 1: กระบวนทัศน์การเรียนรู้แบบต่อเนื่อง (Continual Learning Paradigms) และเหตุผลเชิงวิชาการในการเลือก Experience Replay (สำหรับ Intro & Section 2.2)

### 1.1 Stability-Plasticity Dilemma และ Catastrophic Forgetting ในอนุกรมเวลาการเงิน

ในตลาดการเงินที่มีความไม่คงที่ (Non-Stationarity) และเกิดการเปลี่ยนแปลงแนวคิด (Concept Drift) อย่างต่อเนื่อง แบบจำลองการเรียนรู้เชิงลึกเผชิญกับ **ข้อขัดแย้งระหว่างความเสถียรและความยืดหยุ่น (Stability-Plasticity Dilemma)** อย่างรุนแรง หากแบบจำลองเน้นความยืดหยุ่น (Plasticity) โดยอัปเดตพารามิเตอร์ตามข้อมูลล่าสุดเพียงอย่างเดียว จะเกิด **การลืมแบบหายนะ (Catastrophic Forgetting)** ซึ่งทำลายความรู้เกี่ยวกับสภาวะตลาดในอดีตที่อาจวนกลับมาเกิดซ้ำ (Recurring Regimes) และทำให้แบบจำลองไล่ตามสัญญาณรบกวน (Noise Chasing) ภายใต้สภาวะอัตราส่วนสัญญาณต่อสัญญาณรบกวนต่ำ (Low Signal-to-Noise Ratio; SNR) ในทางกลับกัน หากแบบจำลองเน้นความเสถียร (Stability) มากเกินไป แบบจำลองจะไม่สามารถปรับตัวต่อการเปลี่ยนโครงสร้างความสัมพันธ์ระหว่างตัวแปรต้นและผลตอบแทนลอการิทึมวันถัดไป (Next-Trading-Day Log Returns) ได้ทันท่วงที

งานวิจัยทางการเงินปี 2025–2026 ยืนยันว่าการอัปเดตแบบลำดับอย่างง่าย (Naive Sequential Fine-Tuning) ก่อให้เกิดการลืมแบบหายนะอย่างมีนัยสำคัญเมื่อสภาวะความผันผวนหรือระบอบตลาดเดิมเวียนกลับมา (Zhuang & Wu, 2026; Rahaman, 2026) ดังนั้น การออกแบบกลไก CL สำหรับกองทุนรวมดัชนีหุ้นสหรัฐฯ อย่าง SPDR S&P 500 ETF (SPY) และ Sector Exchange-Traded Funds (Sector ETFs) จึงจำเป็นต้องคัดเลือกกระบวนทัศน์ที่ควบคุมสมดุลระหว่างการรับรู้สภาวะใหม่และการเก็บรักษาความทรงจำของสภาวะตลาดในอดีตได้อย่างเป็นระบบ

### 1.2 ตารางอนุกรมวิธาน: เปรียบเทียบกระบวนทัศน์การเรียนรู้แบบต่อเนื่อง (Continual Learning Paradigms)

| CL Paradigm | Core Mechanism | Strengths | Limitations in Financial TSF | Representative Papers |
| :--- | :--- | :--- | :--- | :--- |
| **1. Regularization-Based Methods** *(เช่น EWC, LwF, TS-EWC)* | เพิ่มพจน์ลงโทษ (Penalty Term) ในฟังก์ชันสูญเสียเพื่อจำกัดการเปลี่ยนแปลงของพารามิเตอร์ที่สำคัญต่อภารกิจเดิม (เช่น ผ่าน Fisher Information Matrix) หรือใช้ Knowledge Distillation รักษาค่าพยากรณ์เดิม | ไม่ต้องจัดเก็บข้อมูลดิบในอดีต (Zero Data Storage) รักษาสถาปัตยกรรมและความซับซ้อนของพารามิเตอร์คงที่ และคำนวณเพิ่มเติมไม่มาก | ประมาณค่าความสำคัญของพารามิเตอร์ได้ยากภายใต้ Low SNR; ขอบเขตภารกิจ (Task Boundaries) ในตลาดการเงินไม่ชัดเจน; หากสภาวะตลาดเปลี่ยนรุนแรง พจน์ลงโทษจะขัดขวาง Plasticity จนปรับตัวไม่ทัน | Wang et al. (2024); Qian (2025, TS-EWC) |
| **2. Architecture / Parameter-Expansion Methods** *(เช่น Progressive Nets, Dynamic Adapters, Orthogonal Rotation)* | ขยายความจุของโครงข่าย เพิ่มโมดูล/อะแดปเตอร์เฉพาะสภาวะ หรือแยกปริภูมิย่อยของพารามิเตอร์ (Parameter Subspaces) เพื่อลดการรบกวนกันระหว่างระบอบตลาด | ป้องกันการลืมแบบหายนะได้สูงมากเมื่อระบอบตลาดมีความแตกต่างเชิงโครงสร้าง และสามารถจัดสรรความจุให้เหมาะกับความซับซ้อนของแต่ละช่วงเวลา | จำนวนพารามิเตอร์และหน่วยความจำเติบโตตามเวลา (Unbounded Complexity); ขึ้นอยู่กับสถาปัตยกรรมเฉพาะทาง (Model-Dependent) จึงแยกทดสอบข้าม Backbone ได้ยาก; เสี่ยง Overfitting บนข้อมูลรายวันที่มีขนาดจำกัด | Wang et al. (2024); Lin et al. (2026, ORTCL); Rahaman (2026) |
| **3. Replay-Based Methods** *(เช่น Experience Replay, Generative Replay, Stratified ER)* | เก็บรักษาชุดย่อยของตัวอย่างประวัติศาสตร์จริงไว้ในหน่วยความจำจำกัด (Episodic Memory Buffer) หรือสร้างตัวอย่างสังเคราะห์ (Generative Replay) เพื่อนำมาฝึกซ้ำร่วมกับข้อมูลใหม่ | เป็นอิสระจากสถาปัตยกรรม (Model-Agnostic) ควบคุมได้ว่าต้องการรักษาสภาวะตลาดใดไว้ในบัฟเฟอร์ และช่วยรักษาเสถียรภาพของเกรเดียนต์ได้ดีภายใต้ Delayed Supervision | ประสิทธิภาพขึ้นอยู่กับนโยบายการคัดเลือกตัวอย่าง (Buffer Management); การสุ่มแบบสม่ำเสมอ (Uniform Replay) เสี่ยงดึงระบอบที่ขัดแย้งกันมาปนเป (Negative Transfer); มีต้นทุนหน่วยความจำและเวลาคำนวณในการคัดเลือกตัวอย่าง | Rolnick et al. (2019); Zhao et al. (2025); Wang et al. (2025, TWER); Zhuang & Wu (2026); Besnard & Ragot (2026) |
| **4. Hybrid / Fast-Slow Systems** *(เช่น FSNet, DSOF, PADRE)* | ผสานโครงข่ายหรือกลไกสองระดับ ได้แก่ สายเรียนรู้เร็ว (Fast Learner/Adapters) สำหรับการเปลี่ยนแปลงระยะสั้น และสายเรียนรู้ช้า (Slow Memory/Episodic Replay) สำหรับรูปแบบที่เกิดซ้ำ | สร้างสมดุล Stability-Plasticity ได้ดีเยี่ยมในสตรีมข้อมูลออนไลน์ความถี่สูง และจัดการกับความล่าช้าของคำตอบจริง (Delayed Feedback) ได้เป็นระบบ | โครงสร้างระบบซับซ้อนและมีไฮเปอร์พารามิเตอร์จำนวนมาก; มักผูกติดกับสถาปัตยกรรมเฉพาะ (เช่น TCN-based adapters ใน FSNet); แยกประเมินผลกระทบของ "กลไกการเลือกตัวอย่าง" ออกจาก "การปรับเปลี่ยนสถาปัตยกรรม" ได้ยาก | Pham et al. (2023, FSNet); Lau et al. (2025, DSOF); Li et al. (2026, PADRE) |

### 1.3 เหตุผลเชิงวิชาการ: ทำไมงานวิจัยนี้จึงมุ่งเน้น Experience Replay (ER)

การเลือก **Experience Replay (ER)** เป็นกระบวนทัศน์หลักในงานวิจัยนี้ตั้งอยู่บนเหตุผลเชิงระเบียบวิธี 3 ประการที่สอดคล้องกับเป้าหมายการพิสูจน์แนวคิด (Proof-of-Concept) บนตลาด US Equity ETFs:

1. **ความคงที่ของสถาปัตยกรรมและขอบเขตพารามิเตอร์ (Fixed Architecture & Bounded Parameter Complexity):** แตกต่างจากกลุ่ม Parameter-Expansion หรือ Hybrid Adapters ที่ต้องดัดแปลงโครงสร้างโครงข่าย ER ช่วยให้สามารถตรึงสถาปัตยกรรมหลักอย่าง Long Short-Term Memory (LSTM) และ Transformer ให้มีจำนวนพารามิเตอร์คงที่ตลอดระยะเวลาทดสอบ ทำให้เปรียบเทียบความเป็นอิสระต่อแบบจำลอง (Model-Agnostic Generalization) ได้อย่างยุติธรรม
2. **การควบคุมการเก็บรักษาระบอบตลาดอย่างโปร่งใส (Explicit Control over Historical Regime Retention):** ข้อมูลตลาดการเงินรายวันมีขนาดตัวอย่างไม่ใหญ่มากและไม่ติดข้อจำกัดด้านความเป็นส่วนตัวของข้อมูล (Data Privacy) เหมือนงานทางการแพทย์ การจัดเก็บหน้าต่างข้อมูลประวัติศาสตร์จริงในบัฟเฟอร์จึงทำได้ง่ายกว่า Generative Replay (ซึ่งเสี่ยงสร้างข้อมูลสังเคราะห์ที่บิดเบือนลักษณะหางหนาของผลตอบแทน) และเปิดโอกาสให้ผู้วิจัยทดสอบกฎการคัดเลือกตัวอย่างที่อิงกับสภาวะตลาด (Regime-Annotated Selection) ได้โดยตรง
3. **การแยกตัวแปรต้นเชิงทดลองอย่างรัดกุม (Controlled Experimental Isolation):** ภายใต้กรอบ ER ที่มีตารางการอัปเดตคงที่ (Scheduled Quarterly Updates) และงบประมาณการเล่นซ้ำเท่ากัน (Matched Replay Budget) ผู้วิจัยสามารถแยกวัดผลกระทบของ *กลยุทธ์การคัดเลือกตัวอย่างประวัติศาสตร์* ได้อย่างบริสุทธิ์ โดยไม่ปะปนกับการเปลี่ยนแปลงฟังก์ชันสูญเสียหรือการขยายขนาดโครงข่าย

---

## ส่วนที่ 2: ข้อแลกเปลี่ยนระหว่างอำนาจการพยากรณ์และต้นทุนเชิงคำนวณของ Experience Replay (สำหรับ Intro & Section 2.2)

### 2.1 อำนาจการพยากรณ์ (Predictive Power) ภายใต้ Concept Drift

หลักฐานเชิงประจักษ์ช่วงปี 2025–2026 ยืนยันว่า ER ช่วยบรรเทาการเสื่อมถอยของความแม่นยำภายใต้ Concept Drift ได้อย่างมีนัยสำคัญเมื่อเทียบกับแบบจำลองคงที่ (Static Models) และแบบจำลองที่อัปเดตเฉพาะข้อมูลล่าสุด (Rolling/Naive Fine-Tuning) ตัวอย่างสำคัญได้แก่ Zhao et al. (2025) ที่แสดงให้เห็นในงานพยากรณ์ราคาหุ้นว่าการสะสมและเล่นซ้ำประสบการณ์ช่วยลดความคลาดเคลื่อนและยกระดับความเสถียรข้ามสภาวะตลาด ขณะที่ Lau et al. (ICLR 2025) พิสูจน์ในกรอบการประเมินแบบไร้ข้อมูลรั่วไหล (Leakage-Free Online Time-Series Forecasting) ว่าการผสานสายเรียนรู้ช้าแบบ ER เข้าใน Dual-Stream Framework for Online Forecasting (DSOF) ช่วยลด Mean Squared Error (MSE) ได้อย่างชัดเจนภายใต้ภาวะ Delayed Supervision นอกจากนี้ Zhuang & Wu (2026) ยังยืนยันบนข้อมูลพื้นผิวความผันผวนโดยนัย (Implied Volatility Surfaces) ว่าการใช้ ER แบบแบ่งชั้นตามระบอบ (Regime-Stratified ER) ป้องกันการลืมแบบหายนะได้ดีกว่าการอัปเดตแบบลำดับอย่างชัดเจนเมื่อระบอบความผันผวนในอดีตหวนคืน

### 2.2 การประเมินต้นทุนเชิงคำนวณอย่างรัดกุม (Rigorous Cost Trade-Offs)

วรรณกรรมสมัยใหม่ประเมินประสิทธิภาพเชิงคำนวณของ ER ผ่าน 3 ตัวชี้วัดหลัก ได้แก่ **เวลาในการอัปเดตจริง (Wall-Clock Update Time)**, **การใช้หน่วยความจำสูงสุด (Peak Memory Usage)** และ **งบประมาณการเล่นซ้ำ (Replay Budget / Buffer Size)** โดยต้องแยกการเปรียบเทียบออกเป็น 2 มิติอย่างชัดเจนเพื่อความโปร่งใสทางวิชาการ:

1. **ER เทียบกับการฝึกใหม่ทั้งหมดจากศูนย์ (ER vs. Full Retraining from Scratch):** ในมิตินี้ ER ให้ความได้เปรียบเชิงคำนวณอย่างมหาศาล เนื่องจาก Full Retraining ต้องประมวลผลข้อมูลสะสมทั้งหมดตั้งแต่จุดเริ่มต้น ($O(T)$ ที่เติบโตขึ้นทุกไตรมาส) ส่งผลให้ Wall-Clock Time และต้นทุนพลังงานเพิ่มขึ้นเป็นเส้นตรงตามอายุของระบบ ในทางตรงกันข้าม ER ที่มีขนาดบัฟเฟอร์และจำนวนรอบการฝึก (Optimization Budget) คงที่จะควบคุมต้นทุนการอัปเดตให้อยู่ในระดับคงที่ ($O(B + N_{\text{new}})$) ต่อรอบการอัปเดต (Besnard & Ragot, 2026; Wang et al., 2025)
2. **Selective ER เทียบกับ Uniform/Random ER (Selective ER vs. Uniform/Random ER):** ในมิตินี้ ข้อแลกเปลี่ยนมีความละเอียดอ่อนกว่ามาก เนื่องจาก Uniform ER มีต้นทุนการคัดเลือกตัวอย่างแทบเป็นศูนย์ ($O(1)$ ผ่าน Reservoir Sampling) ในขณะที่ Selective ER (เช่น การคำนวณความคล้ายคลึงของบริบท การจัดกลุ่มสามทาง หรือการคำนวณ Attention Weights) เพิ่มภาระงานเพิ่มเติม (Overhead) ทั้งในส่วนของการบำรุงรักษาบัฟเฟอร์ (Buffer Maintenance) และการให้คะแนนความคล้ายคลึง (Similarity Scoring) ดังนั้น งานวิจัยที่รัดกุมจึงจำเป็นต้องรายงาน Wall-Clock Time และ Peak Memory ที่ *รวมต้นทุนการบำรุงรักษาบัฟเฟอร์และการคำนวณความคล้ายคลึงแล้ว* เพื่อพิสูจน์ว่าความแม่นยำด้าน Root Mean Squared Error (RMSE) และ Mean Directional Accuracy (MDA) ที่เพิ่มขึ้นคุ้มค่ากับภาระการคำนวณที่เพิ่มเข้ามาจริง

### 2.3 ข้อค้นพบร่วม ข้อขัดแย้ง และรูปแบบความล้มเหลว (Common Findings, Contradictions & Failure Modes)

การสังเคราะห์วรรณกรรม ER ปี 2025–2026 เผยให้เห็นข้อขัดแย้งและรูปแบบความล้มเหลวที่สำคัญ 3 ประการ ซึ่งมีนัยโดยตรงต่อการออกแบบงานทดลองของ CAR-ER:

- **ความล้มเหลวของ Uniform Replay จากการปนเปื้อนข้ามระบอบ (Regime Misalignment / Negative Transfer):** เมื่อขนาดบัฟเฟอร์มีจำกัด การสุ่มตัวอย่างแบบสม่ำเสมอมีแนวโน้มดึงตัวอย่างจากสภาวะตลาดที่ขัดแย้งกับบริบทปัจจุบันมาฝึกซ้ำ ก่อให้เกิดการถ่ายโอนเชิงลบ (Negative Transfer) ที่บั่นทอนความแม่นยำหลังเกิด Drift (Wang et al., 2025; Li et al., 2026)
- **ผลลัพธ์ที่ขัดแย้งกันของ Selective Replay ข้ามชุดข้อมูล (Dataset-Dependent Inconsistency):** Besnard & Ragot (2026) รายงานข้อค้นพบที่น่าสนใจว่า การสุ่มตัวอย่างด้วย Attention (ER-MHASM) ให้ค่า Mean Absolute Error (MAE) ต่ำกว่าการสุ่มแบบสุ่ม (ER-rand) บนชุดข้อมูล `piezo9` แต่กลับให้ค่า MAE *สูงกว่า* บนชุดข้อมูล `piezo2` สะท้อนว่ากลยุทธ์คัดเลือกตัวอย่างที่ซับซ้อนไม่ได้ชนะ Uniform Replay เสมอไปในทุกโครงสร้างข้อมูล
- **ตัวแปรกวนในการเปรียบเทียบเชิงทดลอง (Confounded Experimental Comparisons):** งานวิจัยจำนวนมากเปรียบเทียบวิธีที่เสนอซึ่งเปลี่ยน *ทั้งกฎการคัดเลือกตัวอย่างและฟังก์ชันสูญเสีย* (เช่น KDAS ใน Besnard & Ragot (2026) ที่เพิ่ม Knowledge Distillation เข้าไปพร้อม Attention Sampling หรือการเปลี่ยนตารางเวลาอัปเดตในงานออนไลน์) กับ Uniform ER พื้นฐาน ทำให้ไม่สามารถสรุปได้อย่างชัดเจนว่าความแม่นยำที่เพิ่มขึ้นเกิดจากการคัดเลือกตัวอย่างที่ดีขึ้นหรือเกิดจากฟังก์ชันสูญเสีย/ตารางอัปเดตที่เปลี่ยนไป

---

## ส่วนที่ 3: กลยุทธ์การคัดเลือกตัวอย่างประวัติศาสตร์และการจัดการบัฟเฟอร์ (สำหรับ Sections 2.2 & 2.4)

### 3.1 ตารางอนุกรมวิธาน: กลยุทธ์การเก็บรักษาบัฟเฟอร์และการสุ่มตัวอย่างเล่นซ้ำ (Buffer Retention & Replay Sampling)

| Selection Family | Selection Mechanism | Strengths | Limitations in Financial TSF | Representative Papers (2025–2026 + Seminal) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Uniform / Random / Reservoir Sampling** | เก็บรักษาและสุ่มตัวอย่างประวัติศาสตร์ด้วยความน่าจะเป็นเท่ากันทุกตัวอย่างผ่าน Reservoir Sampling | เรียบง่าย ต้นทุนคำนวณ $O(1)$ เป็นอิสระจากสถาปัตยกรรม และสะท้อนการแจกแจงรวมในอดีตโดยไม่ลำเอียง | ไม่คำนึงถึงความเกี่ยวข้องกับสภาวะตลาดปัจจุบัน เสี่ยงดึงระบอบตลาดที่ล้าสมัยหรือขัดแย้งกันมาฝึกซ้ำ (Negative Transfer) และอาจพลาดเหตุการณ์วิกฤตที่เกิดไม่บ่อย | Rolnick et al. (2019, CLEAR); Pham et al. (2023, ER baseline) |
| **2. Recency / Time-Decay Sampling** | ให้ความสำคัญกับตัวอย่างล่าสุดผ่าน Memory Bank แบบเลื่อน (FIFO) หรือถ่วงน้ำหนักความน่าจะเป็นแบบลดทอนตามเวลา (Exponential Time Decay) | ปรับตัวได้รวดเร็วต่อ Incremental และ Sudden Drift โดยลดอิทธิพลของโครงสร้างตลาดที่เก่าเกินไป | สูญเสียความทรงจำของระบอบตลาดที่เวียนกลับมาซ้ำ (Recurring Regimes) และภายใต้ Low SNR อาจทำให้แบบจำลอง Overfit ต่อสัญญาณรบกวนระยะสั้น | Chen et al. (2025, LEAF ER baseline); Lau et al. (2025, DSOF) |
| **3. Loss-, Gradient-, or Margin-Based Selection** | คัดเลือกตัวอย่างที่มีความคลาดเคลื่อนสูง (Hard Samples), เกรเดียนต์ขัดแย้งสูง หรืออยู่ใกล้ขอบเขตการตัดสินใจ (เช่น Signal-to-Noise Ratio Margin) | มุ่งเน้นทรัพยากรการฝึกไปยังตัวอย่างที่แบบจำลองยังเรียนรู้ได้ไม่ดีและมีสารสนเทศเชิงจำแนกสูง | ในตลาดการเงินที่มีหางหนา (Heavy Tails) และ Low SNR ตัวอย่างที่มี Loss สูงมักเป็นค่าผิดปกติหรือสัญญาณรบกวน (Outliers/Noise) ทำให้เสี่ยงต่อการจดจำสัญญาณรบกวนแทนสัญญาณจริง | Jiang et al. (2026, C-Margin SVM); Wang et al. (2025, TWER) |
| **4. Attention-Weighted or Distribution-Generation Resampling** | ใช้กลไก Attention คำนวณน้ำหนักความสำคัญของตัวอย่างในบัฟเฟอร์ หรือฝึกตัวสร้างน้ำหนัก (Meta-Resampling) เพื่อจำลองการแจกแจงข้อมูลในอนาคต | ปรับน้ำหนักการเล่นซ้ำได้อย่างยืดหยุ่นแบบ End-to-End และรองรับการเปลี่ยนแปลงการแจกแจงที่คาดการณ์ได้ (Predictable Drift) | มีความซับซ้อนและต้นทุนการฝึกสูง; ผลลัพธ์ไม่สม่ำเสมอข้ามชุดข้อมูล; มักผูกติดกับฟังก์ชันสูญเสียเฉพาะ (เช่น Distillation) ทำให้แยกประเมินผลของตัวเลือกตัวอย่างได้ยาก | Li et al. (2022, DDG-DA); Besnard & Ragot (2026, ER-MHASM/KDAS) |
| **5. Context-, Similarity-, or Regime-Aligned Selection** | คัดเลือกตัวอย่างประวัติศาสตร์ที่มีความคล้ายคลึงกับหน้าต่างบริบทปัจจุบัน (ผ่าน Cosine Similarity, DTW หรือ Embedding) และ/หรือแบ่งกลุ่มตามสภาวะตลาด (Regime Prototypes/Annotations) | สอดคล้องกับธรรมชาติของ Recurring Regimes ในตลาดการเงิน ลด Negative Transfer และสามารถดึงความรู้เฉพาะบริบทกลับมาใช้ได้แม่นยำ | ขึ้นอยู่กับคุณภาพของตัววัดความคล้ายคลึงและการนิยามขอบเขตสภาวะตลาด; เพิ่มต้นทุนการให้คะแนนความคล้ายคลึง; ในงานเดิมมักทำแบบ Test-Time Fine-Tuning รายตัวอย่างมากกว่า Scheduled ER | Chen et al. (2024, SOLID); Zhu et al. (2024, LSR-IGRU); Zhuang & Wu (2026); Li et al. (2026, PADRE) |

### 3.2 บทสรุปช่องว่างงานวิจัยสำหรับ Section 2.2 (Gap Summary)

จากการทบทวนวรรณกรรมด้าน CL และ ER ข้างต้น พบช่องว่างสำคัญที่ยังไม่ได้รับการทดสอบอย่างรัดกุมในงานพยากรณ์ผลตอบแทนตลาดหุ้นและ ETF รายวัน กล่าวคือ **ยังขาดการประเมินเชิงควบคุมที่แยกวัดผลกระทบของการคัดเลือกตัวอย่างประวัติศาสตร์แบบอิงสภาวะตลาดและบริบทปัจจุบัน (Regime-Annotated & Context-Aligned Selection) เทียบกับ Uniform Replay ภายใต้เงื่อนไขที่ตรึงตัวแปรกวนทั้งหมดให้เท่ากัน** ได้แก่ ตารางเวลาอัปเดตคงที่ (Fixed Schedule), งบประมาณการเล่นซ้ำและสัดส่วนข้อมูลใหม่ต่อข้อมูลเล่นซ้ำเท่ากัน (Matched Replay Budget & Mix), ฟังก์ชันสูญเสียเดียวกัน (Identical Objective) และสถาปัตยกรรมหลักที่ต่างขั้วกัน (Controlled Backbones) พร้อมการรายงานต้นทุนการคำนวณที่รวมภาระการบำรุงรักษาบัฟเฟอร์และการคำนวณความคล้ายคลึงอย่างโปร่งใส

---

## ส่วนที่ 4: การสังเคราะห์งานวิจัยข้ามสาย (Cross-Track Research Synthesis) และพิมพ์เขียวการปรับปรุงโครงร่างวิจัย

### 4.1 Cross-Track Research Synthesis (สำหรับนำไปเขียนใน Section 2.4)

เมื่อบูรณาการผลการศึกษาจาก **Round 1 (Concept Drift & ADWIN)**, **Round 2 (Deep Learning Architectures)** และ **Round 3 (CL & ER)** เข้าด้วยกัน สามารถสังเคราะห์ภูมิทัศน์งานวิจัยปี 2025–2026 ออกเป็น 4 ประเด็นหลัก ดังนี้:

- **ความจำกัดของการปรับตัวแบบตั้งรับและออนไลน์ความถี่สูงในตลาด Low SNR:** งานวิจัย Round 1 ชี้ว่าความล่าช้าของคำตอบจริง (Delayed Supervision) และ Low SNR ทำให้นโยบายการอัปเดตทุกวันทำการเสี่ยงต่อการไล่ตามสัญญาณรบกวน ขณะที่ตัวตรวจจับแบบหน้าต่างอย่าง ADWIN มีข้อจำกัดหากใช้แบบออนไลน์กับผลตอบแทนดิบ แต่มีความชอบธรรมเชิงระเบียบวิธีเมื่อใช้แบบออฟไลน์เชิงเหตุและผล (Causal Offline ADWIN) เพื่อแบ่งช่วงสภาวะตลาดโดยปราศจาก Model Bias
- **ความต่างขั้วของสถาปัตยกรรมหลักและพลวัตการลืม:** งานวิจัย Round 2 แสดงว่าไม่มีสถาปัตยกรรมใดชนะขาดในทุกบริบท โดย **LSTM** (อคติเชิงลำดับผ่านสถานะเวียนซ้ำ) และ **Transformer** (อคติความสนใจเชิงโลกแบบขนาน) เป็นสองเสาหลักที่มีกลไกการเกิด Catastrophic Forgetting แตกต่างกันโดยสิ้นเชิง ทำให้เป็นคู่เทียบมาตรฐานที่เหมาะสมที่สุดในการทดสอบความเป็นอิสระต่อแบบจำลอง (Model-Agnostic Generalization)
- **ความจำเป็นของการคัดเลือกตัวอย่างที่สอดคล้องกับระบอบตลาดภายใต้เงื่อนไขควบคุม:** งานวิจัย Round 3 ชี้ว่าแม้ ER จะช่วยรักษาสมดุล Stability-Plasticity และลดต้นทุนเทียบกับ Full Retraining ได้จริง แต่ Uniform Replay เสี่ยงเกิด Negative Transfer ข้ามระบอบตลาด ในขณะที่งาน Selective ER เดิมมักมีตัวแปรกวนจากการเปลี่ยนฟังก์ชันสูญเสียหรือตารางการอัปเดตไปพร้อมกัน

#### ช่องว่างงานวิจัย 3 ประการและการเชื่อมโยงสู่การออกแบบ CAR-ER (Gap-to-Contribution Chain)

| ช่องว่างงานวิจัยที่ค้นพบ (Specific Literature Gaps) | การออกแบบพิสูจน์แนวคิดของ CAR-ER (Mapping to CAR-ER Design) |
| :--- | :--- |
| **Gap 1 (Drift Detection vs. Forgetting):** ตัวตรวจจับอย่าง ADWIN มักถูกนำไปใช้สั่งตัดข้อมูลประวัติศาสตร์ทิ้งทันที (ทำลายความรู้ของ Recurring Regimes) หรือใช้สั่งอัปเดตแบบออนไลน์ที่ไวต่อความผันผวนสุ่ม | **Offline Causal ADWIN Regime Annotation:** CAR-ER แยกบทบาทการตรวจจับออกจากการลืม โดยใช้ ADWIN แบบออฟไลน์ ณ จุดตัดรายไตรมาสเพื่อกำกับช่วงข้อมูลประวัติศาสตร์เป็น *Pre-drift, Post-drift* และ *Steady* โดยไม่ทิ้งข้อมูลเก่าและไม่เกิด Look-Ahead Bias |
| **Gap 2 (Confounded Replay Evaluation):** งาน Selective ER และ Context Adaptation เดิม (เช่น KDAS, SOLID, DDG-DA) มักเปลี่ยนฟังก์ชันสูญเสีย สถาปัตยกรรม หรือความถี่การอัปเดตไปพร้อมกับกฎการเลือกตัวอย่าง ทำให้แยกวัดผลของ "การเลือกตัวอย่าง" ไม่ได้ | **Controlled Scheduled Quarterly Proof-of-Concept:** CAR-ER ตรึงตารางอัปเดตทุกสิ้นไตรมาส ตรึงฟังก์ชันสูญเสีย งบประมาณตัวอย่างเล่นซ้ำ และสัดส่วนข้อมูลใหม่ต่อข้อมูลเล่นซ้ำให้เท่ากับ Uniform Replay ทุกประการ เพื่อทดสอบผลบริสุทธิ์ของการผสาน *Regime Annotations + Current-Context Similarity* พร้อมวัดต้นทุน Wall-Clock Time และ Peak Memory รวม Overhead |
| **Gap 3 (Single-Backbone & Narrow Asset Scope):** งาน CL ทางการเงินจำนวนมากทดสอบเฉพาะสถาปัตยกรรมเดียวหรือหุ้นไม่กี่ตัว ทำให้ไม่ทราบว่ากลยุทธ์ Replay ทำงานสอดคล้องกันข้ามอคติเชิงอุปนัยที่ต่างขั้วและข้ามกลุ่มอุตสาหกรรมหรือไม่ | **Dual-Backbone & Multi-ETF Protocol:** ประเมินผลข้ามคู่สถาปัตยกรรมต่างขั้ว (**LSTM** และ **Transformer**) บนชุดข้อมูล US Equity ETFs ตั้งแต่ระดับตลาดรวม (**SPY** ใน Phase 1) ขยายสู่ **10 Sector ETFs** (Phase 2) ด้วยตัวชี้วัดทั้งขนาดความคลาดเคลื่อน (**RMSE**) และทิศทาง (**MDA**) |

---

### 4.2 พิมพ์เขียวการปรับปรุงโครงร่างวิจัยตามข้อเสนอแนะอาจารย์ที่ปรึกษา (`proposal-feedback.md`)

#### 1. การปรับปรุงภาพรวมและมาตรฐานการอ้างอิง (Global & Reference Hygiene)
- **กฎการเขียนตัวย่อ (Acronym Rule):** ตรวจสอบทุกตัวย่อตั้งแต่หน้าแรกให้ระบุคำเต็มพร้อมตัวย่อในวงเล็บเมื่อปรากฏครั้งแรก เช่น *SPDR S&P 500 Exchange-Traded Fund (SPY)*, *Exchange-Traded Funds (ETFs)*, *Continual Learning (CL)*, *Experience Replay (ER)*, *Adaptive Windowing (ADWIN)*, *Long Short-Term Memory (LSTM)*, *Root Mean Squared Error (RMSE)* และ *Mean Directional Accuracy (MDA)* จากนั้นใช้ตัวย่อเพียงอย่างเดียวตลอดทั้งฉบับ
- **การแก้ไขรายการอ้างอิง (Reference Fixes):** เปลี่ยนการอ้างอิงแบบ arXiv ของงานที่ตีพิมพ์แล้วให้เป็น **Official Published Version** ได้แก่ Rolnick et al. (NeurIPS 2019) และ Pham et al. (ICLR 2023) พร้อมตรวจสอบและแก้ไขลิงก์ของหมายเลข [9] Li et al. (AAAI 2022, DDG-DA) ที่กดแล้วเกิดข้อผิดพลาด

#### 2. แผนการปรับปรุงบทนำ (Introduction — Paragraph-by-Paragraph Plan)
- **ย่อหน้าที่ 1 (รวมย่อหน้า 1 และ 2 เดิมเข้าด้วยกัน):** เปิดประเด็นปัญหา Concept Drift ในการพยากรณ์อนุกรมเวลาการเงิน (เน้นการเปลี่ยนแปลงความสัมพันธ์ $P_t(Y \mid X)$ และปัญหา Low SNR / Delayed Supervision) แล้วเชื่อมตรงสู่ Continual Learning และเหตุผลเชิงภาพรวมว่าทำไม Experience Replay จึงเป็นแนวทางที่น่าสนใจภายใต้สถาปัตยกรรมคงที่ (กระชับ 3–4 ประโยค)
- **ย่อหน้าที่ 2 (Research Gap & Research Question):** ชี้จุดอ่อนของ Uniform Replay ภายใต้บัฟเฟอร์จำกัด (เสี่ยงดึงระบอบตลาดที่ไม่สอดคล้องกับบริบทปัจจุบัน) และข้อจำกัดของงานเดิมที่มักมีตัวแปรกวน จากนั้นตั้งคำถามวิจัยหลักให้คมชัดว่า *การผสานป้ายกำกับสภาวะตลาด (Regime Annotations) เข้ากับความคล้ายคลึงของบริบทปัจจุบัน (Current-Context Similarity) ในการเลือกตัวอย่างเล่นซ้ำ จะช่วยยกระดับความแม่นยำนอกกลุ่มตัวอย่างเหนือกว่า Uniform Replay ภายใต้เงื่อนไขควบคุมเดียวกันหรือไม่*
- **ย่อหน้าที่ 3 (High-Level Overview of CAR-ER — ตัดดีเทลย่อยออก):** นำเสนอแนวคิดหลักและจุดเด่น (Unique Value) ของ **CAR-ER** ในฐานะ Proof-of-Concept แบบกำหนดรอบเวลา (Scheduled Quarterly Updates) ที่ใช้ Offline ADWIN กำกับสภาวะตลาดร่วมกับการวัดความคล้ายคลึงของบริบท เพื่อทดสอบข้ามสองสถาปัตยกรรมต่างขั้ว (LSTM และ Transformer) บน SPY และ 10 Sector ETFs
  - *หมายเหตุสำคัญตามคอมเมนต์อาจารย์:* **ย้ายรายละเอียดเชิงปฏิบัติการ** (เช่น นิยาม Phase 1/Phase 2, การแยกฝึกทีละ ETF, นิยามจุดตัดสิ้นไตรมาส, สูตรคำนวณ log return หลังปิดตลาด, สัดส่วน new-to-replay mix, และรายละเอียดการวัด wall-clock time/peak memory) **ไปไว้ในหัวข้อ Methodology (Section 3)** ทั้งหมด เพื่อไม่ให้ Introduction รกและกระจัดกระจาย
- **ย่อหน้าที่ 4 (Placeholder สำหรับ Final Report):** เว้นช่องโครงสร้างไว้สำหรับสรุป *Unique Contributions* เป็นข้อ ๆ (Bullet Points) เช่น (1) กรอบการทดลองแบบควบคุมของ CAR-ER, (2) ผลวิเคราะห์เชิงประจักษ์ข้าม LSTM/Transformer และ 11 ETFs, และ (3) ข้อค้นพบด้านข้อแลกเปลี่ยนระหว่างความแม่นยำกับต้นทุนคำนวณ *(ระบุหมายเหตุไว้ว่าจะเติมข้อมูลจริงหลังการทดลองเสร็จสมบูรณ์ใน Final Report)*

#### 3. แผนการปรับปรุงงานวิจัยที่เกี่ยวข้อง (Related Work — Roadmap & Transitions)
- **เพิ่มย่อหน้านำเรื่องก่อนขึ้น 2.1 (Section 2 Roadmap Paragraph):** เขียน 1 ย่อหน้าสั้น (3–4 ประโยค) อธิบายโครงสร้างของ Section 2 ว่าแบ่งออกเป็น 4 หัวข้อย่อยที่เชื่อมโยงกันเป็นลำดับ ได้แก่ (2.1) ปัญหา Concept Drift และตระกูลตัวตรวจจับเพื่อวางเหตุผลการใช้ Offline ADWIN, (2.2) ภาพรวม Continual Learning และการเจาะลึก Experience Replay, (2.3) ภูมิทัศน์สถาปัตยกรรม Deep Learning เพื่อวางเหตุผลคู่เทียบ LSTM/Transformer, และ (2.4) การสังเคราะห์งานด้าน Drift Adaptation เพื่อเชื่อมช่องว่างทั้งหมดเข้าสู่ CAR-ER
- **หัวข้อ 2.1 (Concept Drift & Drift Detection):** เปลี่ยนจากการเล่าปัญหาแล้วสรุปใช้ ADWIN ทันที มาเป็นการจัดกลุ่มงานวิจัยเป็น 3 ตระกูลตัวตรวจจับ (Supervised Error-Based, Unsupervised Window/Distribution-Based, Deep Representation-Based) พร้อมสรุปข้อดี-ข้อเสียของแต่ละกลุ่ม แล้วจึงสรุปเหตุผลเชิงวิชาการว่าทำไมจึงเลือก **Offline ADWIN** (และระบุข้อควรระวังเรื่อง non-i.i.d. และการใช้สัญญาณความผันผวน/โมเมนต์ลำดับสูง)
- **หัวข้อ 2.2 (Continual Learning & Experience Replay):** เริ่มด้วยภาพรวม 4 กระบวนทัศน์ของ CL (จากตารางส่วนที่ 1) -> เจาะจงเหตุผลที่เลือก ER -> ทบทวนกลยุทธ์การเลือกตัวอย่างในบัฟเฟอร์ (จากตารางส่วนที่ 3) -> **เพิ่มย่อหน้าขมวดสรุปท้าย 2.2** ที่ชี้ข้อค้นพบร่วม ข้อขัดแย้ง (เช่น ผลของ ER-MHASM vs. ER-rand) และ Gap เรื่องการเปรียบเทียบภายใต้เงื่อนไขควบคุม
- **หัวข้อ 2.3 (Deep Learning Models for Financial TSF):** ยกเลิกการอ้างอิงเพียง 2 Preprints (Bilokon & Qiu; Mohanty) แต่แทนที่ด้วยการสังเคราะห์ 5 ตระกูลสถาปัตยกรรมจากงานตีพิมพ์ปี 2025–2026 (LSTM, GRU, Transformer, Mamba/SSM, TCN + ข้อสังเกตเรื่อง Linear/MLP) แล้วสรุปเหตุผลเชิงระเบียบวิธีในการเลือก **LSTM + Transformer** เป็นคู่เทียบต่างขั้ว (Maximally Contrasting Inductive Biases)
- **หัวข้อ 2.4 (Concept Drift Adaptation & Research Synthesis):** เชื่อมโยง 2 ย่อหน้าแรก (งานออนไลน์อย่าง FSNet/PROCEED/TD-IVDM และงาน Context/Resampling อย่าง SOLID/DDG-DA/LSR-IGRU) เข้ากับย่อหน้าสุดท้ายด้วย **ย่อหน้าสังเคราะห์ Research Landscape และ 3 Literature Gaps** (จากส่วนที่ 4.1) เพื่อให้ผู้อ่านเห็นชัดเจนว่า CAR-ER ถูกออกแบบมาเพื่อเติมเต็มช่องว่างใดอย่างเป็นระบบ

---

## ส่วนที่ 5: สารบบเอกสารอ้างอิงจำแนกตามหมวดหมู่ (Categorized Reference Directory)

### (A) Continual Learning Surveys & Paradigms

1. **Cossu, A., Carta, A., Lomonaco, V., & Bacciu, D. (2021).** Continual learning for recurrent neural networks: An empirical evaluation. *Neural Networks*, 143, 607–627.
   - **DOI/URL:** [https://doi.org/10.1016/j.neunet.2021.07.021](https://doi.org/10.1016/j.neunet.2021.07.021)
   - **Status:** `[Journal]`
   - **Proposal Usage Note:** Supports Sections 2.2 and 2.3 by explaining how dense recurrent state entanglement in LSTMs produces catastrophic forgetting dynamics fundamentally distinct from feedforward/attention architectures.

2. **Lin, L., Zhang, X., Zhang, Q., Wang, S., & Xia, K. (2026).** ORTCL: Towards Continual Learning of Time Series Foundation Models on Streaming Data via Orthogonal Rotation. *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-26)*, 40(28), 23541–23549.
   - **DOI/URL:** [https://doi.org/10.1609/aaai.v40i28.39526](https://doi.org/10.1609/aaai.v40i28.39526)
   - **Status:** `[Conference]`
   - **Proposal Usage Note:** Represents the 2026 parameter-subspace/expansion paradigm in Section 2.2's CL taxonomy, contrasting architecture-coupled continual adaptation against model-agnostic ER.

3. **Pham, Q., Liu, C., Sahoo, D., & Hoi, S. C. H. (2023).** Learning Fast and Slow for Online Time Series Forecasting. *Proceedings of the Eleventh International Conference on Learning Representations (ICLR 2023)*. *(Corrected from arXiv preprint `[7]` in Draft 1 to official ICLR 2023 publication)*.
   - **DOI/URL:** `[DOI/URL Unverified — Official ICLR 2023 OpenReview]`
   - **Status:** `[Conference]`
   - **Proposal Usage Note:** Anchors the Hybrid / Fast-Slow CL paradigm (FSNet) in Section 2.2 and provides a canonical online ER baseline combining reservoir retention with weighted replay loss.

4. **Qian, Y. (2025).** An enhanced Transformer framework with incremental learning for online stock price prediction. *PLOS ONE*, 20(1), e0316955.
   - **DOI/URL:** [https://doi.org/10.1371/journal.pone.0316955](https://doi.org/10.1371/journal.pone.0316955)
   - **Status:** `[Journal]`
   - **Proposal Usage Note:** Anchors the Regularization-Based CL paradigm (Time-Series Elastic Weight Consolidation; TS-EWC) in Section 2.2, illustrating how regularization mitigates forgetting in equity Transformers while risking plasticity constraints under abrupt shifts.

5. **Rahaman, S. U. (2026).** Dynamic Neuroplastic Networks for Financial Decision Making: A Self-Adaptive Approach for Mitigating Catastrophic Forgetting in Continual Learning. *Computational Economics*, 68(1), 457–474.
   - **DOI/URL:** [https://doi.org/10.1007/s10614-025-11057-1](https://doi.org/10.1007/s10614-025-11057-1)
   - **Status:** `[Journal]`
   - **Proposal Usage Note:** Represents dynamic architectural adaptation in financial CL in Section 2.2, reinforcing the severity of catastrophic forgetting in evolving financial markets while highlighting parameter-complexity trade-offs.

6. **Wang, L., Zhang, X., Su, H., & Zhu, J. (2024).** A Comprehensive Survey of Continual Learning: Theory, Method and Application. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 46(8), 5362–5383.
   - **DOI/URL:** [https://doi.org/10.1109/TPAMI.2024.3367329](https://doi.org/10.1109/TPAMI.2024.3367329)
   - **Status:** `[Journal]`
   - **Proposal Usage Note:** Primary authoritative taxonomy anchor for the Introduction and Section 2.2 defining the stability-plasticity dilemma and categorizing regularization, architectural expansion, and replay-based CL paradigms.

---

### (B) Experience Replay & Cost/Performance Trade-offs

7. **Besnard, Q., & Ragot, N. (2026).** Attention-based experience replay for knowledge distillation: An efficient model-agnostic continual learning strategy for multivariate time series forecasting. *Information Sciences*, 762, Article 124241. *(Published online 2026; issue dated 2027)*.
   - **DOI/URL:** [https://doi.org/10.1016/j.ins.2026.124241](https://doi.org/10.1016/j.ins.2026.124241)
   - **Status:** `[Journal]`
   - **Proposal Usage Note:** Crucial for Section 2.2 to substantiate model-agnostic fixed-buffer ER efficiency and to expose two key gaps: inconsistent gains of attention-based sampling over random replay across datasets and confounded comparisons when pairing selection with knowledge distillation (KDAS).

8. **Lau, Y.-y. A., Shao, Z., & Yeung, D.-Y. (2025).** Fast and Slow Streams for Online Time Series Forecasting Without Information Leakage. *Proceedings of the Thirteenth International Conference on Learning Representations (ICLR 2025)*.
   - **DOI/URL:** [https://openreview.net/forum?id=I0n3EyogMi](https://openreview.net/forum?id=I0n3EyogMi)
   - **Status:** `[Conference]`
   - **Proposal Usage Note:** Supports the Introduction and Section 2.2 by demonstrating how slow-stream ER stabilizes forecasting under leakage-free delayed supervision, while showing modest daily-update gains on noisy $H = 1$ financial data.

9. **Rolnick, D., Ahuja, A., Schwarz, J., Lillicrap, T., & Wayne, G. (2019).** Experience Replay for Continual Learning. *Advances in Neural Information Processing Systems (NeurIPS 2019)*, 32, 350–360. *(Corrected from arXiv preprint `[4]` in Draft 1 to official NeurIPS 2019 publication)*.
   - **DOI/URL:** `[DOI/URL Unverified — Official NeurIPS 2019 Proceedings]`
   - **Status:** `[Conference]`
   - **Proposal Usage Note:** Seminal anchor for Experience Replay (CLEAR) in Section 2.2 establishing the mixing of fresh and replayed observations via bounded reservoir buffers.

10. **Wang, J., Ju, Y., Dong, P., & Ju, T. (2025).** Three-way experience replay for the prediction under concept drift. *Applied Intelligence*, 55(18), Article 1137.
    - **DOI/URL:** [https://doi.org/10.1007/s10489-025-07024-w](https://doi.org/10.1007/s10489-025-07024-w)
    - **Status:** `[Journal]`
    - **Proposal Usage Note:** Substantiates Section 2.2's predictive-power and buffer-management synthesis by showing that selective admission, sampling, and eviction (TWER) lowers MSE by over 12% versus standard replay baselines under concept drift.

11. **Zhao, C., Hu, P., & Yao, X. (2025).** Exploiting experience accumulation in stock price prediction with continual learning. *Applied Soft Computing*, 170, Article 112658.
    - **DOI/URL:** [https://doi.org/10.1016/j.asoc.2024.112658](https://doi.org/10.1016/j.asoc.2024.112658)
    - **Status:** `[Journal]`
    - **Proposal Usage Note:** Provides direct equity-forecasting empirical evidence in Section 2.2 that accumulating and replaying historical stock experiences improves out-of-sample adaptability over static and naive sequential baselines.

---

### (C) Historical Sample Selection & Regime/Context Adaptation

12. **Chen, M., Shen, L., Fu, H., Li, Z., Sun, J., & Liu, C. (2024).** Calibration of Time-Series Forecasting: Detecting and Adapting Context-Driven Distribution Shift. *Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '24)*, 341–352.
    - **DOI/URL:** [https://doi.org/10.1145/3637528.3671926](https://doi.org/10.1145/3637528.3671926)
    - **Status:** `[Conference]`
    - **Proposal Usage Note:** Anchors context- and similarity-aligned historical sample selection (SOLID) in Sections 2.2 and 2.4, contrasting per-sample test-time fine-tuning against CAR-ER's scheduled quarterly replay design.

13. **Chen, W., Zhu, Z., Zhang, Y., Shen, L., Yang, L., Wen, Q., & Sun, L. (2025).** Learning to Extrapolate and Adjust: Two-Stage Meta-Learning for Concept Drift in Online Time Series Forecasting. *Proceedings of the Thirty-Fourth International Joint Conference on Artificial Intelligence (IJCAI 2025)*, 4869–4877.
    - **DOI/URL:** [https://doi.org/10.24963/ijcai.2025/542](https://doi.org/10.24963/ijcai.2025/542)
    - **Status:** `[Conference]`
    - **Proposal Usage Note:** Anchors recency-based memory banks (as its ER baseline) and meta-learning drift extrapolation (LEAF) in Sections 2.2 and 2.4, highlighting the high offline training cost of meta-learners relative to scheduled ER.

14. **Jiang, Z., Zou, H., Zhang, D., Cai, Q., Li, Y., Liu, F., & Qin, X. (2026).** Adaptive financial time series classification: Leveraging historical samples from signal-to-noise ratio margins. *Neural Processing Letters*, 58, Article 56.
    - **DOI/URL:** [https://doi.org/10.1007/s11063-026-11866-x](https://doi.org/10.1007/s11063-026-11866-x)
    - **Status:** `[Journal]`
    - **Proposal Usage Note:** Anchors the Margin/SNR-Based historical sample selection family (C-Margin SVM) in Section 2.2, motivating selective historical reuse in equity markets while noting its classification-specific formulation.

15. **Li, W., Yang, X., Liu, W., Xia, Y., & Bian, J. (2022).** DDG-DA: Data Distribution Generation for Predictable Concept Drift Adaptation. *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-22)*, 36(4), 4092–4100. *(Flagged from `[9]` in Draft 1: advisor reported broken DOI link; use official AAAI OJS article page below and verify prior to submission)*.
    - **DOI/URL:** [https://ojs.aaai.org/index.php/AAAI/article/view/20327](https://ojs.aaai.org/index.php/AAAI/article/view/20327) *(Official DOI `10.1609/aaai.v36i4.20327` — verify active redirect)*
    - **Status:** `[Conference]`
    - **Proposal Usage Note:** Anchors the Distribution-Generation / Learned Resampling family in Sections 2.2 and 2.4, demonstrating the value of weighting historical financial samples (IC 0.1312 vs. 0.1178 for rolling retraining) while motivating CAR-ER's lightweight non-parametric selection.

16. **Li, X., Teng, F., Zhou, C., & Duan, Q. (2026).** Beyond Uniform Updates: Drift Pattern Aware Online Time Series Forecasting Under Delayed Feedback. *Proceedings of the Thirty-Fifth International Joint Conference on Artificial Intelligence (IJCAI 2026)*, 4518–4526.
    - **DOI/URL:** [https://doi.org/10.24963/ijcai.2026/503](https://doi.org/10.24963/ijcai.2026/503)
    - **Status:** `[Conference]`
    - **Proposal Usage Note:** Supports Sections 2.2 and 2.4 by demonstrating how combining current context with a regime prototype bank (PADRE) stabilizes updates under delayed feedback and outperforms uniform adaptation rules.

17. **Zhu, P., Li, Y., Hu, Y., Liu, Q., Cheng, D., & Liang, Y. (2024).** LSR-IGRU: Stock trend prediction based on long short-term relationships and improved GRU. *Proceedings of the 33rd ACM International Conference on Information and Knowledge Management (CIKM '24)*, 5135–5142.
    - **DOI/URL:** [https://doi.org/10.1145/3627673.3680012](https://doi.org/10.1145/3627673.3680012)
    - **Status:** `[Conference]`
    - **Proposal Usage Note:** Supports Section 2.4 by illustrating cosine similarity for financial return sequences, while distinguishing its cross-stock relationship modeling from CAR-ER's within-ETF historical-window similarity matching.

18. **Zhuang, J., & Wu, X. (2026).** Continual learning for implied volatility surfaces under regime shifts. *Finance Research Letters*, 101(Part C), Article 110046.
    - **DOI/URL:** [https://doi.org/10.1016/j.frl.2026.110046](https://doi.org/10.1016/j.frl.2026.110046)
    - **Status:** `[Journal]`
    - **Proposal Usage Note:** Directly anchors Regime-Stratified Experience Replay in financial markets for Sections 2.2 and 2.4, providing 2026 empirical evidence that regime-aware replay prevents catastrophic forgetting when past market regimes recur.