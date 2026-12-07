import torch
import torch.nn.functional as F
from typing import Dict, Any, Tuple, List
from transformers import AutoTokenizer, AutoModelForMaskedLM

CANONICAL_AMINO_ACIDS = list("ARNDCQEGHILKMFPSTWYV")
ESM2_MAX_RESIDUES = 1022  # 1024 max positions minus <cls> and <eos>


class ZeroShotVariantScorer:
    """
    Zero-Shot Clinical Variant Effect Scorer using Meta's ESM-2 Protein Language Model.
    Computes masked-marginal Log-Likelihood Ratio (Delta LLR) by masking the mutated coordinate i:
        Delta LLR = log P(x_i = wt | X_{-i}) - log P(x_i = mut | X_{-i})
    following Meier et al. (2021) [ESM-1v].
    """
    def __init__(self, model_name: str = "facebook/esm2_t6_8M_UR50D", device: str = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name).to(self.device)
        self.model.eval()

        vocab = self.tokenizer.get_vocab()
        self.aa_token_ids: List[int] = [
            vocab[aa] for aa in CANONICAL_AMINO_ACIDS if aa in vocab
        ]

    def find_mutation_position(self, wt_seq: str, mut_seq: str) -> Tuple[int, str, str]:
        """Identifies the 1-indexed residue mutation position and characters."""
        min_len = min(len(wt_seq), len(mut_seq))
        for i in range(min_len):
            if wt_seq[i] != mut_seq[i]:
                return i + 1, wt_seq[i], mut_seq[i]
        return 0, "", ""

    def _extract_centered_window(self, seq: str, pos: int) -> Tuple[str, int]:
        """Extracts a centered window of at most ESM2_MAX_RESIDUES around 1-indexed pos."""
        if len(seq) <= ESM2_MAX_RESIDUES:
            return seq, pos
        half = ESM2_MAX_RESIDUES // 2
        start = max(0, (pos - 1) - half)
        end = min(len(seq), start + ESM2_MAX_RESIDUES)
        start = max(0, end - ESM2_MAX_RESIDUES)
        return seq[start:end], pos - start

    def score_sequence_pair(self, wt_seq: str, mut_seq: str) -> Dict[str, Any]:
        wt_seq = wt_seq.strip().upper()
        mut_seq = mut_seq.strip().upper()

        pos, wt_res, mut_res = self.find_mutation_position(wt_seq, mut_seq)
        if pos == 0:
            # Identical sequence pair: zero evolutionary disruption
            return {
                "gene_position": 0,
                "wildtype_residue": wt_seq[0] if wt_seq else "",
                "mutant_residue": mut_seq[0] if mut_seq else "",
                "zero_shot_llr_score": 0.0,
                "log_likelihood_wt": 0.0,
                "log_likelihood_mut": 0.0,
                "pathogenicity_prob": round(float(torch.sigmoid(torch.tensor((0.0 - 1.5) / 2.0)).item()), 4),
                "site_entropy": 0.0,
                "prediction": "Benign / Tolerated",
                "confidence_percent": round(float((1.0 - torch.sigmoid(torch.tensor((0.0 - 1.5) / 2.0)).item()) * 100), 2),
                "foundation_model": self.model_name
            }

        window_wt, local_pos = self._extract_centered_window(wt_seq, pos)

        # Tokenize centered reference sequence and mask the target coordinate i
        tokens_wt = self.tokenizer(window_wt, return_tensors="pt")
        input_ids_masked = tokens_wt["input_ids"].clone().to(self.device)

        # Index of mutated residue (accounting for <cls> token at index 0)
        token_idx = min(local_pos, input_ids_masked.size(1) - 2)
        if self.tokenizer.mask_token_id is not None:
            input_ids_masked[0, token_idx] = self.tokenizer.mask_token_id

        with torch.no_grad():
            outputs_masked = self.model(input_ids=input_ids_masked)
            logits_pos = outputs_masked.logits[0, token_idx]  # [vocab_size]
            log_probs = F.log_softmax(logits_pos, dim=-1)

            vocab = self.tokenizer.get_vocab()
            wt_token_id = vocab[wt_res] if wt_res in vocab else tokens_wt["input_ids"][0, token_idx].item()
            mut_token_id = vocab[mut_res] if mut_res in vocab else wt_token_id

            # Masked-Marginal Log-Probabilities: log P(x_i | X_{-i})
            lp_wt = float(log_probs[wt_token_id].item())
            lp_mut = float(log_probs[mut_token_id].item())

            # Delta LLR: Positive indicates wildtype is evolutionarily favored over mutant
            llr_score = float(lp_wt - lp_mut)

            # Fixed prior sigmoid transfer (tau=1.5, gamma=2.0)
            pathogenicity_prob = float(torch.sigmoid(torch.tensor((llr_score - 1.5) / 2.0)).item())

            # Shannon entropy (natural log) over the 20 canonical amino acids
            aa_logits = logits_pos[self.aa_token_ids]
            aa_probs = F.softmax(aa_logits, dim=-1)
            entropy = float(-(aa_probs * torch.log(aa_probs + 1e-12)).sum().item())

        classification = "Pathogenic / Deleterious" if llr_score >= 1.5 else "Benign / Tolerated"
        confidence = max(pathogenicity_prob, 1.0 - pathogenicity_prob) * 100

        return {
            "gene_position": pos,
            "wildtype_residue": wt_res,
            "mutant_residue": mut_res,
            "zero_shot_llr_score": round(llr_score, 4),
            "log_likelihood_wt": round(lp_wt, 4),
            "log_likelihood_mut": round(lp_mut, 4),
            "pathogenicity_prob": round(pathogenicity_prob, 4),
            "site_entropy": round(entropy, 4),
            "prediction": classification,
            "confidence_percent": round(confidence, 2),
            "foundation_model": self.model_name
        }
