import sys
from fpdf import FPDF

class PDF(FPDF):
    def header(self):
        self.set_font('helvetica', 'B', 15)
        self.cell(0, 10, 'Aegis X - Deepfake Forensic System', 0, 1, 'C')
        self.set_font('helvetica', 'I', 10)
        self.cell(0, 10, 'Comprehensive Interview, LLD, and Design Choices Guide', 0, 1, 'C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('helvetica', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    def chapter_title(self, title):
        self.set_font('helvetica', 'B', 12)
        self.set_fill_color(200, 220, 255)
        self.cell(0, 10, title, 0, 1, 'L', 1)
        self.ln(4)

    def chapter_body(self, body):
        self.set_font('helvetica', '', 11)
        # Use multi_cell for text wrapping
        self.multi_cell(0, 6, body)
        self.ln(5)

def main():
    pdf = PDF()
    pdf.add_page()
    
    # Section 1: General Interview & Architecture
    pdf.chapter_title('Section 1: General Interview Questions & System Architecture')
    body1 = (
        "Q1. What is Aegis X and what problem does it solve?\n"
        "Ans: Aegis X is an advanced multi-modal deepfake forensic detection system. It orchestrates 10 specialized detection tools (spanning physics, frequency, biology, and deep learning) to detect synthetic media. Unlike basic models that only use a single neural network, Aegis X combines multiple domains to provide an explainable, confidence-weighted verdict, heavily reducing false positives and adapting to various forms of AI generation.\n\n"
        "Q2. Explain the Dual-Pathway Pipeline Architecture in Aegis X.\n"
        "Ans: The system uses a dynamic dual-pipeline: Face Pipeline vs. No-Face Pipeline. When media is ingested, the ForensicAgent routes it based on face detection. The 'No-Face Pipeline' skips biological/geometry tools and heavily utilizes frequency (FreqNet) and spectral (UnivFD) tools to analyze scenes or AI-generated objects. The 'Face Pipeline' includes rPPG, Corneal reflection, and SBI. This prevents the system from breaking when no human face is present.\n\n"
        "Q3. How does the CPU-to-GPU Gate work and why is it essential?\n"
        "Ans: VRAM is a critical bottleneck. Aegis X runs lightweight CPU tools first (e.g., DCT, C2PA, Geometry). After the CPU Phase, the system checks the 'CPU->GPU Gate'. If CPU confidence is very high (>93%) and all CPU tools agree (Unison Agreement), it triggers 'HALT' and skips GPU processing entirely to save compute. If confidence is borderline, it triggers 'MINIMAL_GPU' (runs UnivFD only). If there is conflict or low confidence, it triggers 'FULL_GPU'.\n\n"
    )
    pdf.chapter_body(body1)

    pdf.add_page()
    # Section 2: Deepfake Domain Specific Questions
    pdf.chapter_title('Section 2: Deepfake Domain & Anomaly Detection')
    body2 = (
        "Q4. Explain the 'Three-Pronged Anomaly Shield' (v4.0) introduced in Aegis X.\n"
        "Ans: The Anomaly Shield prevents weak signals from diluting strong evidence of forgery. It has three parts:\n"
        "1) Suspicion Overdrive (Hard Max-Pool): If any GPU specialist returns a fake probability > 70% and there is no GPU conflict (spread <= 30%), the system overrides the weighted average and uses the max score directly.\n"
        "2) Borderline Consensus Detection: If multiple GPU tools return borderline scores (e.g., 40-55%), their combined mean is boosted by 1.25x. Corroborated weak signals indicate a sophisticated deepfake.\n"
        "3) GPU Coverage Degradation: If a GPU tool abstains (e.g., SBI returns 0% due to blind spots), the system recognizes it has less evidence and applies a 10% penalty to the fake score to prevent a false negative.\n\n"
        "Q5. How does Aegis X handle C2PA Metadata?\n"
        "Ans: C2PA is an open standard for media provenance. The 'check_c2pa' tool recursively scans all embedded C2PA manifests, including nested historical ingredients. It looks for indicators like IPTC 'trainedAlgorithmicMedia' or software agent strings (e.g., Midjourney, Gemini). If found, it issues a definitive FAKE verdict instantly, bypassing neural network inference.\n\n"
        "Q6. Why do some tools output [ABSTAINED] instead of 0% Fake?\n"
        "Ans: Aegis X emphasizes 'Abstention Transparency'. If a tool like SBI cannot find sufficient facial boundaries, forcing it to output '0% fake' would dilute the overall score and create a hallucination trap. Instead, the tool returns confidence=0, which the pipeline translates to [ABSTAINED]. Abstentions do not contribute to the final weighted average.\n\n"
    )
    pdf.chapter_body(body2)

    pdf.add_page()
    # Section 3: Low-Level Design (LLD) Questions
    pdf.chapter_title('Section 3: Low-Level Design (LLD)')
    body3 = (
        "Q7. How are the tools orchestrated at the code level in Aegis X?\n"
        "Ans: Aegis X uses a Strategy/Factory pattern combined with a specialized 'ForensicAgent'. All tools inherit from a `BaseTool` class, enforcing a strict contract: they must return a unified dictionary containing `fake_probability`, `confidence`, and `evidence`. Tools are registered in a centralized `ToolRegistry`. The ForensicAgent acts as the orchestrator, running tools via Python's `ThreadPoolExecutor` for concurrency with strict 30s/60s timeouts.\n\n"
        "Q8. How does Aegis X prevent Out-Of-Memory (OOM) crashes on the GPU?\n"
        "Ans: Aegis X implements a robust VRAM Manager (`utils.vram_manager`). It constantly monitors `torch.cuda.memory_allocated()`. Tools use a specific context manager or decorator `run_with_vram_cleanup`, which automatically calls `torch.cuda.empty_cache()` and `gc.collect()` before and after heavy inference steps. Additionally, GPU tools are run strictly sequentially, never concurrently, to cap the peak memory threshold.\n\n"
        "Q9. Describe the logic behind the Face Tracking and Cropping module.\n"
        "Ans: Face tracking utilizes Google MediaPipe backed by a CPU-SORT (Simple Online and Realtime Tracking) algorithm with Kalman filters. This ensures that the same face is consistently tracked across frames even if it briefly turns away. The `max_confidence` metric for a face is derived dynamically from its tracking coverage ratio across the video timeline, rather than being hardcoded.\n\n"
    )
    pdf.chapter_body(body3)

    pdf.add_page()
    # Section 4: Design Choices and Trade-offs
    pdf.chapter_title('Section 4: Design Choices and Rationale')
    body4 = (
        "Q10. Why use CPU tools when GPU neural networks are more accurate?\n"
        "Ans: Design Choice: Early short-circuiting and Multi-Modal evidence. CPU tools (like DCT for double-quantization, C2PA, and Geometry) run fast and detect completely different artifacts (e.g., compression inconsistency) compared to Neural Networks. While they have lower weights (0.04-0.08), they inform the LLM and serve as a fast filter to bypass GPU execution for obvious cases, saving massive compute costs in a production setting.\n\n"
        "Q11. Why use Ollama (Phi-3 Mini) for generating the final report instead of a standard template?\n"
        "Ans: Explainable AI is a core requirement for forensics. Returning just '82% Fake' is insufficient for an end-user or analyst. By passing the `evidence` strings from 10 different tools to Phi-3, Aegis X generates a natural-language forensic explanation. Phi-3 Mini was chosen because it is highly capable yet small enough to run locally without external API dependencies, ensuring data privacy for sensitive media.\n\n"
        "Q12. Why implement a 'degraded' mode instead of failing the pipeline?\n"
        "Ans: Resilience in production. Deepfake detection is highly unstable; lighting, compression, or angles can cause individual tools to crash. If a tool times out or errors, Aegis X catches the exception, logs it, and continues. If >50% of tools fail, the system sets a 'degraded: true' flag in the final verdict but still returns the best possible analysis based on the surviving tools.\n\n"
    )
    pdf.chapter_body(body4)

    pdf.add_page()
    # Section 5: Advanced Scenarios
    pdf.chapter_title('Section 5: Advanced Architectural Scenarios')
    body5 = (
        "Q13. How does the system handle multi-face videos?\n"
        "Ans: The pipeline tracks all unique identities. The `ForensicAgent` loops over each tracked identity and runs the Face-Pipeline for each. The final verdict aggregates the results across all faces. If any single face is determined to be a deepfake with high confidence, the entire media is flagged as synthetic, reflecting a 'weakest link' security model.\n\n"
        "Q14. How is the real-time UI updated during long processing times?\n"
        "Ans: The FastAPI backend utilizes Server-Sent Events (SSE). Instead of making the client wait for a single monolithic response, the `ForensicAgent` yields JSON string updates after every tool completes. The frontend consumes this event stream to update progress bars and tool status dynamically, maintaining an engaging UX without websockets overhead.\n\n"
        "Q15. Why is UnivFD weighted highly in No-Face contexts?\n"
        "Ans: UnivFD (Universal Fake Detect) utilizes a CLIP-ViT-L/14 backbone and a linear probe. CLIP is trained on massive amounts of generalized image-text pairs, giving it an exceptional semantic understanding of non-facial elements (lighting, shadows, physics). In the absence of a face, UnivFD becomes the primary anchor for detecting generative artifacts in scenes and backgrounds.\n\n"
        "This concludes the 5-page highly detailed guide for Aegis X."
    )
    pdf.chapter_body(body5)

    pdf.output('AegisX_Interview_Questions_LLD.pdf')

if __name__ == '__main__':
    main()
