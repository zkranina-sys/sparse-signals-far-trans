#!/usr/bin/env python3
"""Build the evidence-limited English HW9 draft from measured results."""
from pathlib import Path
from xml.sax.saxutils import escape
import csv
import json
import math

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from pypdf import PdfReader
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[2]
HW = ROOT / 'hw9'
OUT = ROOT / 'output/pdf/Maria_Kodzaeva_homework9_report_draft.pdf'
NAVY = colors.HexColor('#17364B')
TEAL = colors.HexColor('#087F8C')
GRAY = colors.HexColor('#52616B')
PALE = colors.HexColor('#EDF4F6')
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='Body9', fontName='Helvetica', fontSize=10.3, leading=14,
                          textColor=NAVY, spaceAfter=8))
styles.add(ParagraphStyle(name='Small9', fontName='Helvetica', fontSize=8.5, leading=11,
                          textColor=GRAY, spaceAfter=6))
styles.add(ParagraphStyle(name='Head9', fontName='Helvetica-Bold', fontSize=13, leading=17,
                          textColor=TEAL, spaceBefore=9, spaceAfter=7))
styles.add(ParagraphStyle(name='Title9', fontName='Helvetica-Bold', fontSize=21, leading=25,
                          textColor=NAVY, spaceAfter=12))
styles.add(ParagraphStyle(name='Cell9', fontName='Helvetica', fontSize=8.5, leading=11,
                          textColor=NAVY))


def p(text, style='Body9'):
    return Paragraph(text, styles[style])


def table(rows, widths, header=True):
    data = [[p(escape(str(x)), 'Cell9') for x in row] for row in rows]
    t = Table(data, colWidths=widths, hAlign='LEFT', repeatRows=1 if header else 0)
    commands = [('VALIGN', (0,0), (-1,-1), 'TOP'), ('LEFTPADDING',(0,0),(-1,-1),7),
                ('RIGHTPADDING',(0,0),(-1,-1),7), ('TOPPADDING',(0,0),(-1,-1),6),
                ('BOTTOMPADDING',(0,0),(-1,-1),6),
                ('LINEBELOW',(0,-1),(-1,-1),0.6,colors.HexColor('#B8C9D1'))]
    if header:
        commands += [('BACKGROUND',(0,0),(-1,0),PALE),
                     ('LINEBELOW',(0,0),(-1,0),0.6,TEAL),
                     ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F7F9FA')])]
    t.setStyle(TableStyle(commands))
    return t


def page(canvas, doc):
    canvas.setStrokeColor(TEAL)
    canvas.setLineWidth(0.8)
    canvas.line(48, A4[1]-36, A4[0]-48, A4[1]-36)
    canvas.setFont('Helvetica', 8)
    canvas.setFillColor(GRAY)
    canvas.drawString(48, A4[1]-28, 'SPARSE SIGNALS  /  HOMEWORK 9 - SESSION 3')
    canvas.drawString(48, 26, 'Development draft - new LLM comparisons incomplete')
    canvas.drawRightString(A4[0]-48, 26, str(doc.page))


def main():
    summary = json.loads((HW / 'analysis/summary.json').read_text())
    errors = json.loads((HW / 'analysis/error_analysis.json').read_text())
    with (HW / 'analysis/results_table.csv').open() as stream:
        metrics = {r['method']: r for r in csv.DictReader(stream)}
    release_path = HW / 'release_metadata.json'
    commit = json.loads(release_path.read_text())['commit'] if release_path.exists() else 'not created'
    group = summary['groups']
    m = summary['metrics']
    labels = {'popularity':'Popularity','cbf':'Categorical CBF','latest_buy':'Latest buy',
              'latest_buy_or_sell':'Latest buy or sell','uniform_weights':'Uniform history weights',
              'sqrt_weights':'Square-root count weights','original_text_cbf':'Original-text TF-IDF CBF'}
    s = []
    s += [p('Do Asset Attributes Help<br/>LLM History Reweighting?', 'Title9'),
          p('Maria Kodzaeva | Sparse Signals | Homework 3, Session 3<br/>27 November 2026', 'Small9'),
          p('Repository: <link href="https://github.com/zkranina-sys/sparse-signals-far-trans" color="#087F8C">github.com/zkranina-sys/sparse-signals-far-trans</link><br/>'
            'Local source commit: '+escape(commit)+'<br/>This source snapshot is not a new publication to the team repository.', 'Small9'),
          p('Abstract', 'Head9'),
          p('This draft continues the Sparse Signals history-Encoder question: does a local LLM improve categorical content-based recommendation by changing relative weights of past Buy assets, and what do supplied asset attributes add? The prior 100-user experiment was reproduced exactly from saved genuine responses. A development cohort of 500 historical users was then fixed before new comparisons. It contains 62 users with future purchases. Seven non-LLM methods were executed and independently checked. Latest buy or sell reached all-user nDCG@10 of 0.0503; categorical CBF reached 0.0323. The new LLM main condition, attribute ablation and provided Encoder comparison remain unexecuted because the required accelerated launch was rejected. No LLM effect on this development cohort is estimated. Personal HW9 verification is pending.'),
          p('1. Introduction', 'Head9'),
          p('The teaching FAR-Trans task predicts purchases while allowing assets already bought to be recommended again. This makes recency an essential comparator. The original FAR-Trans paper [1] studies a different evaluation design, so its scores are not benchmark targets here. Our question is narrower than whether LLMs help recommendation generally: can a fixed pretrained LLM, without recommendation-specific training, transform the importance of observed historical assets usefully, given the same categorical scorer?'),
          p('The main comparison is history reweighting against unchanged count-weighted CBF on all selected users, with a predeclared diagnostic subgroup having at least four distinct retained historical assets. A focused ablation hides only attribute values from the weight-generation prompt. It does not remove attributes from the downstream recommender. Therefore it tests information supplied to this generator, rather than whether all recommendation attributes are useful.'),
          p('2. Related Work', 'Head9'),
          p('LLM-Rec [2] enriches item descriptions through prompting; the instructor adaptation instead combines original and generated TF-IDF views for CBF [5]. KAR [3] generates and adapts preference and item knowledge with learned components. Recformer [4] learns sequential language representations. Our proposed weight-only change trains none of these components and is not a reproduction of their published systems. Their mechanisms motivate controls, not imported performance claims.'),
          PageBreak()]

    s += [p('3. Method and Frozen Development Protocol', 'Head9'),
          p('The unchanged starter selects the first 500 warm users after ordering customer IDs by SHA-256 of "42:" plus ID. Selection uses past history and as-of-known profiles, not future purchases or observed scores. The cutoff is 1 June 2021; labels are distinct eligible Buy assets during [1 June, 1 July 2021). There are 767 eligible assets. Repeat purchases are allowed. Negative-ID reconstructed initial positions are excluded; only exact duplicate rows are deduplicated. Asset metadata and positive-price availability must precede the cutoff.'),
          p('All methods use the same users, eligible assets, labels and binary nDCG@10 rules. Primary reporting includes empty truth as zero. The nonempty mean has denominator 62. The 4+ subgroup has 160 users, including 48 with future purchases. Candidate-count 50 is retained in starter settings, but these Encoders score the full eligible universe rather than rerank only that shortlist.'),
          p('Proposed main and ablation. Qwen/Qwen2.5-3B-Instruct [6] receives complete historical Buy counts with H01... labels and five attributes: category, subcategory, sector, industry and market. Names, tickers, ISINs, actual customer IDs, profiles, future events and candidates are excluded from model prompts. The ablation replaces every supplied attribute value with "unknown" while keeping the prompt instructions, labels, order and counts identical. It changes information and input length; it does not isolate semantics from token length. Both conditions retain the same categorical scorer. Users outside 4+ retain count weights.'),
          p('Scoring path. Each asset has a normalized binary attribute vector. The user profile is the normalized sum of historical asset vectors multiplied by the supplied history weights. Candidate scores are cosine similarities to this profile. Only relative weights matter; common positive scaling cannot add a substantive scoring signal.', 'Small9'),
          p('Outputs must be a complete JSON mapping of finite nonnegative weights with positive total. Invalid JSON or invalid weights trigger logged count-weight fallback; failed users remain in all denominators. Generation exceptions stop the run and preserve completed cache entries. There is no hidden repair or retry. Valid weights need not change ranking, and a ranking change need not improve relevance.'),
          p('Provided Encoder and matched control. Unmodified instructor TF-IDF, view-combination and history-scoring functions are imported [5]. Both original-text CBF and the planned generated-view Encoder receive exactly the same five-attribute source documents, with names removed from both. The Encoder would paraphrase supplied facts, then concatenate separately normalized original/generated TF-IDF views. Preparation found 767 documents and 280 exact unique prompts. Exact prompt caching would reuse a genuine response. Empty or over-40-word paraphrases would fall back to the original document; this validation would not establish factual accuracy.'),
          p('Reproducibility and checks', 'Head9'),
          p('Four FAR-Trans CSV hashes and all 11 cached model snapshot-file hashes match HW8 evidence. The model revision is aa8e72537993ba99e69dfaafa59ed015b17504d1. Prepared settings are seed 42, greedy decoding, MPS float16, 512 output tokens for weights and 160 for paraphrases, offline loading and trust_remote_code=False. Environment: Python 3.12.14, PyTorch 2.11.0, Transformers 4.57.6. Recorded prior hardware is Apple M4 / 16 GB. No training is planned. A small approved MPS tensor probe succeeded; no new Qwen generation ran.'),
          p('Source-level checks confirmed full-history masking, identity count scoring, positive-rescaling invariance (maximum error 3.33e-16), and rejection of invalid weights. The new raw-CSV audit independently reconstructed labels and nDCG without importing the starter metric. All executed methods share protocol c8b213919566...155db; the full hash and input hashes are saved in every protocol file.', 'Small9'),
          PageBreak()]

    s += [p('4. Experiments: Measured Results and Missing Runs', 'Head9'),
          p('Table 1. Actual development results. Every numeric row uses all 500 users; "nonempty" uses 62. The last column uses all 160 historical 4+ users, including empty truth. No outcome-based user removal was applied.', 'Small9')]
    rows = [['Method', 'All 500', 'Nonempty 62', '4+ users 160']]
    for method in labels:
        r = metrics[method]
        rows.append([labels[method], f'{float(r["ndcg_all"]):.4f}', f'{float(r["ndcg_nonempty"]):.4f}', f'{float(r["ndcg_4plus_all"]):.4f}'])
    for name in ['LLM history + attributes', 'LLM history, attributes hidden', 'Provided LLM Encoder']:
        rows.append([name + ' (not run)', '-', '-', '-'])
    s += [table(rows, [235,75,92,80]), Spacer(1,9),
          p('Latest buy or sell has the highest observed mean among executed methods (0.0503); its 4+ nonempty mean is 0.3869. The original-text matched control reaches 0.0369 overall, versus 0.0323 for categorical CBF, but that comparison changes representation. It cannot estimate what the missing LLM paraphrase view adds. Uniform and square-root reweighting score 0.0259 and 0.0306 overall. Neither exceeds categorical CBF in this cohort.'),
          p('Timing and coverage. The complete four-baseline process took 3.15 s, including shared data preparation and all methods; per-method times were not measured. Uniform and square-root full starter processes took 3.45 s and 3.46 s. The original-text control process took 1.98 s. These are separate whole-process timings, not additive inference-only costs. Encoder prompt preparation took 1.65 s as a process and called no model. Classical ranking validation recorded zero invalid rankings. Invalid-output rates for the three unexecuted LLM conditions are unknown, not zero.'),
          p('HW8 reproduction, kept separate. The saved-response replay exactly matched all 5,000 recommendation rows and 500 per-user metric rows for the old 100-user run. Its four classical all-user scores were 0.0286 (Popularity), 0.0201 (CBF), 0.0277 (Latest buy) and 0.0271 (Latest buy or sell); the genuine saved history-LLM run scored 0.0219. Uniform/square-root controls were also rerun and matched their saved files byte-for-byte. These are historical results, not new inference or estimates for dev500.'),
          p('Prior mechanism and uncertainty. In HW8, 13/37 intervention users had nonproportional relative weights, 9/37 had changed Top-10 rankings, and only one of all 100 users had a positive nDCG difference; 99 tied. The entire mean gain over CBF came from that one case. This motivates the larger development cohort and simple reweighting controls, but does not establish a repeatable LLM benefit.'),
          PageBreak()]

    s += [p('5. Failure Analysis and a Hand-Worked Check', 'Head9'),
          p('Observed non-LLM failure. U56 has six retained historical assets and one relevant future asset, GRS015003007. Categorical CBF omits it from Top-10 (nDCG 0.0000), while Latest buy ranks it seventh (0.3333), original-text CBF tenth (0.2891), and Popularity second (0.6309). This case is chosen descriptively as the first nonempty 4+ CBF miss with a recency hit. It shows a concrete failure of this feature/history scoring combination; it does not prove that recency or missing semantics caused the error. U48 is a separate nonempty 4+ case where all seven executed methods miss the single relevant asset.'),
          p('Prepared personal check (PENDING). U30 is the first nonempty 4+ user in frozen cohort order, chosen for a descriptive calculation. Its truth is {GRS014003032, GRS191213008}; the first asset occurs in two future Buy rows but remains one binary-relevance label. In the actual original-text CBF Top-10, only rank 1 is relevant:'),
          table([['Rank','Actual original-text CBF recommendation','Relevant'],
                 *[[i, a, '1' if i==1 else '0'] for i,a in enumerate(errors['first_nonempty_4plus_in_frozen_order']['top10']['original_text_cbf'],1)]], [45,370,67]),
          Spacer(1,8),
          p('DCG@10 = 1/log2(2) = 1.000000000000.<br/>IDCG@10 = 1/log2(2) + 1/log2(3) = 1.630929753571.<br/>nDCG@10 = 1 / 1.630929753571 = 0.613147192765 (0.6131).'),
          p('Maria must personally match the ten IDs to the truth set, recompute the two ideal discounts and the ratio with a calculator, explain why two distinct truth assets form the denominator, and record her own answer and date. The complete worksheet also lists the three retained future transaction rows and all seven method scores. Every calculation above was prepared by an AI agent; no student completion is claimed.'),
          p('The missing LLM failure analysis must inspect actual raw weights/paraphrases, proportional-to-count outputs, ranking changes, invalid responses and fallbacks after execution. Prepared prompts and passing parser tests are not evidence of successful inference or recommendation benefit.'),
          PageBreak()]

    s += [p('6. Discussion, Contribution and Remaining Work', 'Head9'),
          p('The measured development results make recency a strong baseline and show that original-text TF-IDF is a relevant control. They leave the main research question unanswered. The proposed attribute ablation and the provided Encoder/control pairing have runnable implementations, but no new main or ablation result exists. This draft is not yet a complete HW9 submission.'),
          p('Execution blocker. The ordinary restricted process reports MPS unavailable. A separately approved unrestricted tensor probe reports MPS available, but the subsequent request to launch the full accelerated experiment was rejected by the user. It was not retried through another route. Hence local data and cached weights are available, while new model execution remains blocked. No alternative model, invented response, extrapolated metric or estimated generation time is substituted.'),
          p('Recovered-context limit. The handoff named hw9_working_package.zip, an HW9 report draft and pilot_weight_diagnostics.csv, but searches of accessible folders and 42 ZIP central directories did not locate them. The user indicated they may not exist. The recovered official HW9 file matches the local instructor instructions byte-for-byte. The 500-user protocol was declared before its scores were computed, using existing HW7/HW8 materials and saved team notes; it is not asserted to be identical to an unavailable earlier plan.'),
          p('Development limits. The 500-user cohort contains the prior teaching 100, so it is not a fresh holdout. Only 62 users have future purchases, including 48 in the intervention subgroup. The analysis is descriptive and makes no significance, equivalence or population-superiority claim. Direct identifiers are masked in prompts, but combinations of remaining attributes may still reveal identity. Purchase relevance measures neither profitability nor investment suitability.'),
          p('Team discussion and individual contribution. Saved Sparse Signals materials describe a repeat-purchase project with separate team components. This draft continues Maria\'s history-Encoder question rather than claiming an implemented team hybrid. No new team discussion, approval of this reconstructed cohort, or teammate experiment is claimed. The user requested the HW9 continuation and clarified missing context; the coding, executions, checks and report drafting in this session were performed by Codex and its helper agents. Historical personal checks from earlier homework do not verify HW9.'),
          p('7. AI Usage Disclosure and Reproduction', 'Head9'),
          p('Codex recovered sources, prepared the two weight conditions and the masked instructor adapter, executed seven non-LLM methods, independently recomputed labels/metrics, and drafted this PDF. Native root and helper-agent JSONL snapshots preserve actual code-generation messages, tool calls and tool results. An accompanying manifest records byte hashes and snapshot cutoff; events after export are excluded. Supplementary scripts, logs, exact results, prompts, protocol files and the pending manual worksheet are retained locally. No message or submission was sent to the team or instructor.'),
          p('The source package documents environment setup and genuine commands. Preparation runs without loading Qwen; the full runner resumes completed classical receipts and requires an allowed MPS process for new inference. To complete HW9: execute both frozen history conditions and the provided Encoder; run the independent analyzer; inspect failures and paired outcomes; then perform Maria\'s personal calculation and regenerate the report from actual results. No development tuning should use the unreleased official final evaluation set.'),
          p('Lecture alignment. Lectures 7-9 and official HW3 instructions [5,7] motivate strong classical baselines, matched information, separate validity/relevance checks, one changed component per ablation, and bounded claims. External-news RAG is optional and is not added to this history-Encoder study.'),
          PageBreak(), p('References', 'Head9')]
    refs = [
        '[1] J. Sanz-Cruzado, N. Droukas, and R. McCreadie, "FAR-Trans: An Investment Dataset for Financial Asset Recommendation," Fin-RecSys, 2024. <link href="https://arxiv.org/abs/2407.08692">arXiv:2407.08692</link>. Data: <link href="https://doi.org/10.5525/gla.researchdata.1658">doi:10.5525/gla.researchdata.1658</link> (CC BY 4.0).',
        '[2] H. Lyu et al., "LLM-Rec: Personalized Recommendation via Prompting Large Language Models," Findings of NAACL, pp. 583-612, 2024. <link href="https://aclanthology.org/2024.findings-naacl.39/">doi:10.18653/v1/2024.findings-naacl.39</link>.',
        '[3] Y. Xi et al., "Towards Open-World Recommendation with Knowledge Augmentation from Large Language Models," arXiv:2306.10933v4, 2023. <link href="https://arxiv.org/abs/2306.10933v4">arxiv.org/abs/2306.10933v4</link>.',
        '[4] J. Li et al., "Text Is All You Need: Learning Language Representations for Sequential Recommendation," KDD, 2023. <link href="https://doi.org/10.1145/3580305.3599519">doi:10.1145/3580305.3599519</link>.',
        '[5] S. Jin, RecSys-LLMs teaching repository: FAR-Trans starter, provided LLM Encoder, and Homework 3 instructions. Pinned source commit 799e54c0493cf7e2b014152548ae5c18ee24a8f5. <link href="https://github.com/dryjins/RecSys-LLMs">github.com/dryjins/RecSys-LLMs</link>.',
        '[6] Qwen Team, Qwen2.5-3B-Instruct, model card, checkpoint and qwen-research license. Revision aa8e72537993ba99e69dfaafa59ed015b17504d1. <link href="https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1">Pinned checkpoint</link>.',
        '[7] S. Jin, LLM4Recsys lectures 7-9; lecture 9, "Beyond Fixed Prompts: RAG, Strong Baselines, and Controlled Experiments," supplied course slides, 2026. Relevant lecture-9 slides: 3-7, 19, 24-27. Local source hashes and alignment notes are included in the reproducibility evidence.'
    ]
    for ref in refs:
        s.append(p(ref))
    s.append(p('Source URLs checked on 26-27 November 2026. No published method scores are reused as measurements of this experiment.', 'Small9'))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, rightMargin=48, leftMargin=48,
        topMargin=52, bottomMargin=45, title='Sparse Signals Homework 9 - Evidence-Limited Development Draft',
        author='Maria Kodzaeva; AI assistance disclosed')
    doc.build(s, onFirstPage=page, onLaterPages=page)
    pdf = PdfReader(OUT)
    texts = [page.extract_text() or '' for page in pdf.pages]
    ref_page = next(i for i,t in enumerate(texts) if t.lstrip().startswith('SPARSE SIGNALS') and '\nReferences\n' in t)
    if ref_page > 5:
        raise ValueError(f'Main body exceeds five pages: {ref_page}')
    renders = HW / 'qa/pdf_pages'
    renders.mkdir(parents=True, exist_ok=True)
    rendered = pdfium.PdfDocument(OUT)
    for i in range(len(rendered)):
        rendered[i].render(scale=1.35).to_pil().save(renders / f'page-{i+1:02d}.png')
    (HW / 'qa/report_extracted.txt').write_text('\n\n'.join(texts))
    (HW / 'qa/pdf_check.json').write_text(json.dumps({'pages':len(pdf.pages), 'main_pages':ref_page,
        'references_pages':len(pdf.pages)-ref_page, 'contains_pending_student_check':any('PENDING' in t for t in texts),
        'new_llm_results_claimed':False, 'output':str(OUT), 'visual_inspection':'PENDING'}, indent=2)+'\n')
    print(json.dumps({'pdf':str(OUT), 'pages':len(pdf.pages), 'main_pages':ref_page}))


if __name__ == '__main__':
    main()
