---
name: academic-paper-reader
description: Exhaustive, step-by-step academic paper and textbook chapter analyzer. Reads every section, equation, figure, and footnote without skipping details, and explains complex math and concepts in simple, intuitive language with analogies and worked toy examples. Use when the user shares an academic paper, arXiv/book URL, PDF, or asks to read/explain a research paper or textbook chapter in detail.
---
# Academic Paper & Textbook Deep Reader (`academic-paper-reader`)

A structured workflow for dissecting academic papers, research articles, and textbook chapters **step by step without skipping a single detail**, while keeping the explanation **simple, intuitive, and accessible even to beginners**.

## Core Principles

1. **Zero-Skip Completeness (不放过任何细节)**: Cover every section, subsection, equation, figure, table, assumption, and subtle caveat in order. Never summarize 5 pages into 2 vague sentences.
2. **Intuition Before Formalism (先讲人话，再讲公式)**: Every technical concept starts with an everyday analogy or concrete picture before introducing mathematical symbols.
3. **Decode Every Equation (公式逐符号拆解 + 手算小例子)**: For every numbered equation, list what each symbol means, explain *why* the equation has that shape, and walk through a tiny concrete numerical example (e.g., 1D array or 2×2 matrix) whenever helpful.
4. **Surface Hidden Nuances (挖掘作者的潜台词与坑)**: Highlight mathematical vs. engineering differences, edge cases, failure modes, and what the authors explicitly state they *do not* cover.

---

## Step-by-Step Execution Workflow

### Step 1: Acquire & Inventory the Full Source
- Retrieve the **complete** content (do not stop at truncated previews).
  - For web pages/HTML books: use `google:browse`, and if output is truncated, fetch and extract all sections cleanly into a scratch file so every section and equation is verified.
  - For local PDFs/files: read all pages/sections using `view_file` or extraction scripts.
- Build a **complete Section/Equation/Figure inventory** before writing the breakdown so no section is omitted.

### Step 2: Big Picture Overview (1-Minute Mental Map)
Start with a concise, jargon-free overview:
- **Title, Authors, Context**: What is this work and where does it sit in the field?
- **The Core Problem**: What was broken or inefficient before this work?
- **The One-Sentence Intuition**: What is the central idea in plain everyday terms?
- **Chapter / Paper Roadmap**: A short bullet map or Mermaid diagram showing how all sections connect from start to finish.

### Step 3: Section-by-Section Exhaustive Breakdown
Walk through **every section and subsection in exact order** (`Section 1`, `Section 2`, ...). For each section, include:

1. **Plain-Language Summary & Analogy (通俗大白话 + 生活比喻)**: Explain the core idea so someone with zero background grasps *why* it exists.
2. **Key Terms Decoded (核心术语对照)**: Keep original English terms alongside clear explanations (e.g., *Equivariance 等变性* vs. *Invariance 不变性*).
3. **Equation-by-Equation Walkthrough (公式逐个拆解)**:
   - Write the equation clearly using LaTeX (`$$...$$`).
   - Explain every symbol, index, and subscript/superscript.
   - Give a **mini worked example** (e.g., plugging in small numbers) when the math is non-trivial.
4. **Figures & Tables Explained (图表深度解读)**: For every important figure/table, explain *what is being compared* and *the key takeaway*.
5. **Subtle Details, Edge Cases & Caveats (容易遗漏的细节与边界条件)**: Capture author remarks about assumptions, failure cases, computational complexity ($O(\cdot)$), memory costs, and practical implementation differences.

### Step 4: Synthesis & Engineering Bridge
- **End-to-End Architecture / Data Flow**: Summarize how all parts fit together in practice (using a Mermaid diagram or step table).
- **Theory vs. Practice Bridge**: Note how textbook definitions map to modern libraries (e.g., PyTorch/NumPy conventions, default parameters, historical vs. modern usage).

### Step 5: Critical Review & Self-Check Quiz
- **Limitations & Open Scope**: What did the authors intentionally leave out, or what has evolved since publication?
- **3–5 Quick Self-Check Questions**: Include concise answers so the reader can test whether they genuinely understood the fine details.

---

## Output & Formatting Rules

- Match the user's language (e.g., Chinese with original English academic terms preserved in parentheses).
- For multi-section papers or full textbook chapters, write the full walkthrough as a **Markdown Artifact** (`UserFacing: true`, `RequestFeedback: false`) so it is easy to read, save, and revisit without cluttering chat. Then briefly point the user to the artifact in your final reply.
- Use clean KaTeX math (`$...$` / `$$...$$`), structured tables, GitHub alerts (`> [!NOTE]`, `> [!IMPORTANT]`, `> [!TIP]`), and Mermaid diagrams (`flowchart`, `sequenceDiagram`, etc.) where helpful.