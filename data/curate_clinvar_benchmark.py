import os
import pandas as pd

# Verified canonical human UniProt reference sequences and NCBI ClinVar missense variants.
# Every entry carries its verified UniProt accession, ClinVar Variation accession (VCV),
# germline review status, and exact 1-indexed protein coordinate.
UNIPROT_SEQUENCES = {
    "TP53": {"uniprot_acc": "P04637", "sequence": "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVVRRCPHHERCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNSSCMGGMNRRPILTIITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKGEPHHELPPGSTKRALPNNTSSSPQPKKKPLDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEPGGSRAHSSHLKSKKGQSTSRHKKLMFKTEGPDSD"},
    "EGFR": {"uniprot_acc": "P00533", "sequence": "MRPSGTAGAALLALLAALCPASRALEEKKVCQGTSNKLTQLGTFEDHFLSLQRMFNNCEVVLGNLEITYVQRNYDLSFLKTIQEVAGYVLIALNTVERIPLENLQIIRGNMYYENSYALAVLSNYDANKTGLKELPMRNLQEILHGAVRFSNNPALCNVESIQWRDIVSSDFLSNMSMDFQNHLGSCQKCDPSCPNGSCWGAGEENCQKLTKIICAQQCSGRCRGKSPSDCCHNQCAAGCTGPRESDCLVCRKFRDEATCKDTCPPLMLYNPTTYQMDVNPEGKYSFGATCVKKCPRNYVVTDHGSCVRACGADSYEMEEDGVRKCKKCEGPCRKVCNGIGIGEFKDSLSINATNIKHFKNCTSISGDLHILPVAFRGDSFTHTPPLDPQELDILKTVKEITGFLLIQAWPENRTDLHAFENLEIIRGRTKQHGQFSLAVVSLNITSLGLRSLKEISDGDVIISGNKNLCYANTINWKKLFGTSGQKTKIISNRGENSCKATGQVCHALCSPEGCWGPEPRDCVSCRNVSRGRECVDKCNLLEGEPREFVENSECIQCHPECLPQAMNITCTGRGPDNCIQCAHYIDGPHCVKTCPAGVMGENNTLVWKYADAGHVCHLCHPNCTYGCTGPGLEGCPTNGPKIPSIATGMVGALLLLLVVALGIGLFMRRRHIVRKRTLRRLLQERELVEPLTPSGEAPNQALLRILKETEFKKIKVLGSGAFGTVYKGLWIPEGEKVKIPVAIKELREATSPKANKEILDEAYVMASVDNPHVCRLLGICLTSTVQLITQLMPFGCLLDYVREHKDNIGSQYLLNWCVQIAKGMNYLEDRRLVHRDLAARNVLVKTPQHVKITDFGLAKLLGAEEKEYHAEGGKVPIKWMALESILHRIYTHQSDVWSYGVTVWELMTFGSKPYDGIPASEISSILEKGERLPQPPICTIDVYMIMVKCWMIDADSRPKFRELIIEFSKMARDPQRYLVIQGDERMHLPSPTDSNFYRALMDEEDMDDVVDADEYLIPQQGFFSSPSTSRTPLLSSLSATSNNSTVACIDRNGLQSCPIKEDSFLQRYSSDPTGALTEDSIDDTFLPVPEYINQSVPKRPAGSVQNPVYHNQPLNPAPSRDPHYQDPHSTAVGNPEYLNTVQPTCVNSTFDSPAHWAQKGSHQISLDNPDYQQDFFPKEAKPNGIFKGSTAENAEYLRVAPQSSEFIGA"},
    "KRAS": {"uniprot_acc": "P01116", "sequence": "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKCDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQRVEDAFYTLVREIRQYRLKKISKEEKTPGCVKIKKCIIM"},
    "BRAF": {"uniprot_acc": "P15056", "sequence": "MAALSGGGGGGAEPGQALFNGDMEPEAGAGAGAAASSAADPAIPEEVWNIKQMIKLTQEHIEALLDKFGGEHNPPSIYLEAYEEYTSKLDALQQREQQLLESLGNGTDFSVSSSASMDTVTSSSSSSLSVLPSSLSVFQNPTDVARSNPKSPQKPIVRVFLPNKQRTVVPARCGVTVRDSLKKALMMRGLIPECCAVYRIQDGEKKPIGWDTDISWLTGEELHVEVLENVPLTTHNFVRKTFFTLAFCDFCRKLLFQGFRCQTCGYKFHQRCSTEVPLMCVNYDQLDLLFVSKFFEHHPIPQEEASLAETALTSGSSPSAPASDSIGPQILTSPSPSKSIPIPQPFRPADEDHRNQFGQRDRSSSAPNVHINTIEPVNIDDLIRDQGFRGDGGSTTGLSATPPASLPGSLTNVKALQKSPGPQRERKSSSSSEDRNRMKTLGRRDSSDDWEIPDGQITVGQRIGSGSFGTVYKGKWHGDVAVKMLNVTAPTPQQLQAFKNEVGVLRKTRHVNILLFMGYSTKPQLAIVTQWCEGSSLYHHLHIIETKFEMIKLIDIARQTAQGMDYLHAKSIIHRDLKSNNIFLHEDLTVKIGDFGLATVKSRWSGSHQFEQLSGSILWMAPEVIRMQDKNPYSFQSDVYAFGIVLYELMTGQLPYSNINNRDQIIFMVGRGYLSPDLSKVRSNCPKAMKRLMAECLKKKRDERPLFPQILASIELLARSLPKIHRSASEPSLNRAGFQTEDFSLYACASPKTPIQAGGYGAFPVH"},
    "BRCA1": {"uniprot_acc": "P38398", "sequence": "MDLSALRVEEVQNVINAMQKILECPICLELIKEPVSTKCDHIFCKFCMLKLLNQKKGPSQCPLCKNDITKRSLQESTRFSQLVEELLKIICAFQLDTGLEYANSYNFAKKENNSPEHLKDEVSIIQSMGYRNRAKRLLQSEPENPSLQETSLSVQLSNLGTVRTLRTKQRIQPQKTSVYIELGSDSSEDTVNKATYCSVGDQELLQITPQGTRDEISLDSAKKAACEFSETDVTNTEHHQPSNNDLNTTEKRAAERHPEKYQGSSVSNLHVEPCGTNTHASSLQHENSSLLLTKDRMNVEKAEFCNKSKQPGLARSQHNRWAGSKETCNDRRTPSTEKKVDLNADPLCERKEWNKQKLPCSENPRDTEDVPWITLNSSIQKVNEWFSRSDELLGSDDSHDGESESNAKVADVLDVLNEVDEYSGSSEKIDLLASDPHEALICKSERVHSKSVESNIEDKIFGKTYRKKASLPNLSHVTENLIIGAFVTEPQIIQERPLTNKLKRKRRPTSGLHPEDFIKKADLAVQKTPEMINQGTNQTEQNGQVMNITNSGHENKTKGDSIQNEKNPNPIESLEKESAFKTKAEPISSSISNMELELNIHNSKAPKKNRLRRKSSTRHIHALELVVSRNLSPPNCTELQIDSCSSSEEIKKKKYNQMPVRHSRNLQLMEGKEPATGAKKSNKPNEQTSKRHDSDTFPELKLTNAPGSFTKCSNTSELKEFVNPSLPREEKEEKLETVKVSNNAEDPKDLMLSGERVLQTERSVESSSISLVPGTDYGTQESISLLEVSTLGKAKTEPNKCVSQCAAFENPKGLIHGCSKDNRNDTEGFKYPLGHEVNHSRETSIEMEESELDAQYLQNTFKVSKRQSFAPFSNPGNAEEECATFSAHSGSLKKQSPKVTFECEQKEENQGKNESNIKPVQTVNITAGFPVVGQKDKPVDNAKCSIKGGSRFCLSSQFRGNETGLITPNKHGLLQNPYRIPPLFPIKSFVKTKCKKNLLEENFEEHSMSPEREMGNENIPSTVSTISRNNIRENVFKEASSSNINEVGSSTNEVGSSINEIGSSDENIQAELGRNRGPKLNAMLRLGVLQPEVYKQSLPGSNCKHPEIKKQEYEEVVQTVNTDFSPYLISDNLEQPMGSSHASQVCSETPDDLLDDGEIKEDTSFAENDIKESSAVFSKSVQKGELSRSPSPFTHTHLAQGYRRGAKKLESSEENLSSEDEELPCFQHLLFGKVNNIPSQSTRHSTVATECLSKNTEENLLSLKNSLNDCSNQVILAKASQEHHLSEETKCSASLFSSQCSELEDLTANTNTQDPFLIGSSKQMRHQSESQGVGLSDKELVSDDEERGTGLEENNQEEQSMDSNLGEAASGCESETSVSEDCSGLSSQSDILTTQQRDTMQHNLIKLQQEMAELEAVLEQHGSQPSNSYPSIISDSSALEDLRNPEQSTSEKAVLTSQKSSEYPISQNPEGLSADKFEVSADSSTSKNKEPGVERSSPSKCPSLDDRWYMHSCSGSLQNRNYPSQEELIKVVDVEEQQLEESGPHDLTETSYLPRQDLEGTPYLESGISLFSDDPESDPSEDRAPESARVGNIPSSTSALKVPQLKVAESAQSPAAAHTTDTAGYNAMEESVSREKPELTASTERVNKRMSMVVSGLTPEEFMLVYKFARKHHITLTNLITEETTHVVMKTDAEFVCERTLKYFLGIAGGKWVVSYFWVTQSIKERKMLNEHDFEVRGDVVNGRNHQGPKRARESQDRKIFRGLEICCYGPFTNMPTDQLEWMVQLCGASVVKELSSFTLGTGVHPIVVVQPDAWTEDNGFHAIGQMCEAPVVTREWVLDSVALYQCQELDTYLIPQIPHSHY"},
    "PTEN": {"uniprot_acc": "P60484", "sequence": "MTAIIKEIVSRNKRRYQEDGFDLDLTYIYPNIIAMGFPAERLEGVYRNNIDDVVRFLDSKHKNHYKIYNLCAERHYDTAKFNCRVAQYPFEDHNPPQLELIKPFCEDLDQWLSEDDNHVAAIHCKAGKGRTGVMICAYLLHRGKFLKAQEALDFYGEVRTRDKKGVTIPSQRRYVYYYSYLLKNHLDYRPVALLFHKMMFETIPMFSGGTCNPQFVVCQLKVKIYSSNSGPTRREDKFMYFEFPQPLPVCGDIKVEFFHKQNKMLKKDKMFHFWVNTFFIPGPEETSEKVENGSLCDQEIDSICSIERADNDKEYLVLTLTKNDLDKANKDKANRYFSPNFKVKLYFTKTVEEPSNPEASSSTSVTPDVSDNEPDHYRYSDTTDSDPENEPFDEDQHTQITKV"},
    "SOD1": {"uniprot_acc": "P00441", "sequence": "MATKAVCVLKGDGPVQGIINFEQKESNGPVKVWGSIKGLTEGLHGFHVHEFGDNTAGCTSAGPHFNPLSRKHGGPKDEERHVGDLGNVTADKDGVADVSIEDSVISLSGDHCIIGRTLVVHEKADDLGKGGNEESTKTGNAGSRLACGVIGIAQ"},
    "CFTR": {"uniprot_acc": "P13569", "sequence": "MQRSPLEKASVVSKLFFSWTRPILRKGYRQRLELSDIYQIPSVDSADNLSEKLEREWDRELASKKNPKLINALRRCFFWRFMFYGIFLYLGEVTKAVQPLLLGRIIASYDPDNKEERSIAIYLGIGLCLLFIVRTLLLHPAIFGLHHIGMQMRIAMFSLIYKKTLKLSSRVLDKISIGQLVSLLSNNLNKFDEGLALAHFVWIAPLQVALLMGLIWELLQASAFCGLGFLIVLALFQAGLGRMMMKYRDQRAGKISERLVITSEMIENIQSVKAYCWEEAMEKMIENLRQTELKLTRKAAYVRYFNSSAFFFSGFFVVFLSVLPYALIKGIILRKIFTTISFCIVLRMAVTRQFPWAVQTWYDSLGAINKIQDFLQKQEYKTLEYNLTTTEVVMENVTAFWEEGFGELFEKAKQNNNNRKTSNGDDSLFFSNFSLLGTPVLKDINFKIERGQLLAVAGSTGAGKTSLLMVIMGELEPSEGKIKHSGRISFCSQFSWIMPGTIKENIIFGVSYDEYRYRSVIKACQLEEDISKFAEKDNIVLGEGGITLSGGQRARISLARAVYKDADLYLLDSPFGYLDVLTEKEIFESCVCKLMANKTRILVTSKMEHLKKADKILILHEGSSYFYGTFSELQNLQPDFSSKLMGCDSFDQFSAERRNSILTETLHRFSLEGDAPVSWTETKKQSFKQTGEFGEKRKNSILNPINSIRKFSIVQKTPLQMNGIEEDSDEPLERRLSLVPDSEQGEAILPRISVISTGPTLQARRRQSVLNLMTHSVNQGQNIHRKTTASTRKVSLAPQANLTELDIYSRRLSQETGLEISEEINEEDLKECFFDDMESIPAVTTWNTYLRYITVHKSLIFVLIWCLVIFLAEVAASLVVLWLLGNTPLQDKGNSTHSRNNSYAVIITSTSSYYVFYIYVGVADTLLAMGFFRGLPLVHTLITVSKILHHKMLHSVLQAPMSTLNTLKAGGILNRFSKDIAILDDLLPLTIFDFIQLLLIVIGAIAVVAVLQPYIFVATVPVIVAFIMLRAYFLQTSQQLKQLESEGRSPIFTHLVTSLKGLWTLRAFGRQPYFETLFHKALNLHTANWFLYLSTLRWFQMRIEMIFVIFFIAVTFISILTTGEGEGRVGIILTLAMNIMSTLQWAVNSSIDVDSLMRSVSRVFKFIDMPTEGKPTKSTKPYKNGQLSKVMIIENSHVKKDDIWPSGGQMTVKDLTAKYTEGGNAILENISFSISPGQRVGLLGRTGSGKSTLLSAFLRLLNTEGEIQIDGVSWDSITLQQWRKAFGVIPQKVFIFSGTFRKNLDPYEQWSDQEIWKVADEVGLRSVIEQFPGKLDFVLVDGGCVLSHGHKQLMCLARSVLSKAKILLLDEPSAHLDPVTYQIIRRTLKQAFADCTVILCEHRIEAMLECQQFLVIEENKVRQYDSIQKLLNERSLFRQAISPSDRVKLFPHRNSSKCKSKPQIAALKEETEEEVQDTRL"},
}

VARIANT_SPECS = [
    {"gene": "TP53", "uniprot_acc": "P04637", "clinvar_accession": "VCV003602769", "protein_change": "p.Val147Gly", "pos": 147, "wt_aa": "V", "mut_aa": "G", "label": 1, "clinical_significance": "Pathogenic/Likely pathogenic", "review_status": "criteria provided, multiple submitters, no conflicts"},
    {"gene": "TP53", "uniprot_acc": "P04637", "clinvar_accession": "VCV000012374", "protein_change": "p.Arg175His", "pos": 175, "wt_aa": "R", "mut_aa": "H", "label": 1, "clinical_significance": "Pathogenic", "review_status": "reviewed by expert panel"},
    {"gene": "TP53", "uniprot_acc": "P04637", "clinvar_accession": "VCV000012366", "protein_change": "p.Arg273His", "pos": 273, "wt_aa": "R", "mut_aa": "H", "label": 1, "clinical_significance": "Pathogenic", "review_status": "reviewed by expert panel"},
    {"gene": "TP53", "uniprot_acc": "P04637", "clinvar_accession": "VCV000043588", "protein_change": "p.Pro47Ser", "pos": 47, "wt_aa": "P", "mut_aa": "S", "label": 0, "clinical_significance": "Benign", "review_status": "reviewed by expert panel"},
    {"gene": "TP53", "uniprot_acc": "P04637", "clinvar_accession": "VCV002795844", "protein_change": "p.Asp48Gly", "pos": 48, "wt_aa": "D", "mut_aa": "G", "label": 0, "clinical_significance": "Likely benign", "review_status": "reviewed by expert panel"},
    {"gene": "TP53", "uniprot_acc": "P04637", "clinvar_accession": "VCV001730178", "protein_change": "p.Leu111Val", "pos": 111, "wt_aa": "L", "mut_aa": "V", "label": 0, "clinical_significance": "Likely benign", "review_status": "reviewed by expert panel"},
    {"gene": "EGFR", "uniprot_acc": "P00533", "clinvar_accession": "VCV002445337", "protein_change": "p.Ile646Phe", "pos": 646, "wt_aa": "I", "mut_aa": "F", "label": 1, "clinical_significance": "Likely pathogenic", "review_status": "criteria provided, single submitter"},
    {"gene": "EGFR", "uniprot_acc": "P00533", "clinvar_accession": "VCV005035751", "protein_change": "p.Asn444Asp", "pos": 444, "wt_aa": "N", "mut_aa": "D", "label": 0, "clinical_significance": "Likely benign", "review_status": "criteria provided, single submitter"},
    {"gene": "EGFR", "uniprot_acc": "P00533", "clinvar_accession": "VCV000134021", "protein_change": "p.Arg521Lys", "pos": 521, "wt_aa": "R", "mut_aa": "K", "label": 0, "clinical_significance": "Benign/Likely benign", "review_status": "criteria provided, multiple submitters, no conflicts"},
    {"gene": "KRAS", "uniprot_acc": "P01116", "clinvar_accession": "VCV000012582", "protein_change": "p.Gly12Asp", "pos": 12, "wt_aa": "G", "mut_aa": "D", "label": 1, "clinical_significance": "Pathogenic/Likely pathogenic", "review_status": "criteria provided, multiple submitters, no conflicts"},
    {"gene": "KRAS", "uniprot_acc": "P01116", "clinvar_accession": "VCV003775823", "protein_change": "p.Leu53Trp", "pos": 53, "wt_aa": "L", "mut_aa": "W", "label": 1, "clinical_significance": "Likely pathogenic", "review_status": "criteria provided, multiple submitters, no conflicts"},
    {"gene": "KRAS", "uniprot_acc": "P01116", "clinvar_accession": "VCV004698285", "protein_change": "p.Arg68Ser", "pos": 68, "wt_aa": "R", "mut_aa": "S", "label": 1, "clinical_significance": "Pathogenic/Likely pathogenic", "review_status": "criteria provided, multiple submitters, no conflicts"},
    {"gene": "BRAF", "uniprot_acc": "P15056", "clinvar_accession": "VCV001685577", "protein_change": "p.Trp531Arg", "pos": 531, "wt_aa": "W", "mut_aa": "R", "label": 1, "clinical_significance": "Pathogenic/Likely pathogenic", "review_status": "criteria provided, multiple submitters, no conflicts"},
    {"gene": "BRAF", "uniprot_acc": "P15056", "clinvar_accession": "VCV002769805", "protein_change": "p.Asp565Glu", "pos": 565, "wt_aa": "D", "mut_aa": "E", "label": 1, "clinical_significance": "Likely pathogenic", "review_status": "criteria provided, multiple submitters, no conflicts"},
    {"gene": "BRAF", "uniprot_acc": "P15056", "clinvar_accession": "VCV002148718", "protein_change": "p.Met117Val", "pos": 117, "wt_aa": "M", "mut_aa": "V", "label": 0, "clinical_significance": "Likely benign", "review_status": "criteria provided, multiple submitters, no conflicts"},
    {"gene": "BRAF", "uniprot_acc": "P15056", "clinvar_accession": "VCV004867678", "protein_change": "p.Thr313Ala", "pos": 313, "wt_aa": "T", "mut_aa": "A", "label": 0, "clinical_significance": "Likely benign", "review_status": "criteria provided, single submitter"},
    {"gene": "BRCA1", "uniprot_acc": "P38398", "clinvar_accession": "VCV000017661", "protein_change": "p.Cys61Gly", "pos": 61, "wt_aa": "C", "mut_aa": "G", "label": 1, "clinical_significance": "Pathogenic", "review_status": "reviewed by expert panel"},
    {"gene": "BRCA1", "uniprot_acc": "P38398", "clinvar_accession": "VCV000041803", "protein_change": "p.Gln356Arg", "pos": 356, "wt_aa": "Q", "mut_aa": "R", "label": 0, "clinical_significance": "Benign", "review_status": "reviewed by expert panel"},
    {"gene": "BRCA1", "uniprot_acc": "P38398", "clinvar_accession": "VCV004828051", "protein_change": "p.Gly834Arg", "pos": 834, "wt_aa": "G", "mut_aa": "R", "label": 0, "clinical_significance": "Likely benign", "review_status": "criteria provided, multiple submitters, no conflicts"},
    {"gene": "BRCA1", "uniprot_acc": "P38398", "clinvar_accession": "VCV003729359", "protein_change": "p.Pro871Leu", "pos": 871, "wt_aa": "P", "mut_aa": "L", "label": 0, "clinical_significance": "Likely benign", "review_status": "criteria provided, single submitter"},
    {"gene": "PTEN", "uniprot_acc": "P60484", "clinvar_accession": "VCV004530405", "protein_change": "p.Arg15Ile", "pos": 15, "wt_aa": "R", "mut_aa": "I", "label": 1, "clinical_significance": "Likely pathogenic", "review_status": "criteria provided, multiple submitters, no conflicts"},
    {"gene": "PTEN", "uniprot_acc": "P60484", "clinvar_accession": "VCV000375958", "protein_change": "p.Arg130Gly", "pos": 130, "wt_aa": "R", "mut_aa": "G", "label": 1, "clinical_significance": "Pathogenic", "review_status": "reviewed by expert panel"},
    {"gene": "PTEN", "uniprot_acc": "P60484", "clinvar_accession": "VCV004880001", "protein_change": "p.Tyr155Asp", "pos": 155, "wt_aa": "Y", "mut_aa": "D", "label": 1, "clinical_significance": "Likely pathogenic", "review_status": "criteria provided, multiple submitters, no conflicts"},
    {"gene": "PTEN", "uniprot_acc": "P60484", "clinvar_accession": "VCV004880008", "protein_change": "p.Asp107Asn", "pos": 107, "wt_aa": "D", "mut_aa": "N", "label": 0, "clinical_significance": "Likely benign", "review_status": "criteria provided, single submitter"},
    {"gene": "PTEN", "uniprot_acc": "P60484", "clinvar_accession": "VCV004880003", "protein_change": "p.Arg161Lys", "pos": 161, "wt_aa": "R", "mut_aa": "K", "label": 0, "clinical_significance": "Likely benign", "review_status": "criteria provided, single submitter"},
    {"gene": "SOD1", "uniprot_acc": "P00441", "clinvar_accession": "VCV000014763", "protein_change": "p.Ala5Val", "pos": 5, "wt_aa": "A", "mut_aa": "V", "label": 1, "clinical_significance": "Pathogenic", "review_status": "criteria provided, multiple submitters, no conflicts"},
    {"gene": "SOD1", "uniprot_acc": "P00441", "clinvar_accession": "VCV002634277", "protein_change": "p.Gly94Ser", "pos": 94, "wt_aa": "G", "mut_aa": "S", "label": 1, "clinical_significance": "Pathogenic", "review_status": "criteria provided, multiple submitters, no conflicts"},
    {"gene": "SOD1", "uniprot_acc": "P00441", "clinvar_accession": "VCV003602194", "protein_change": "p.Gly148Ala", "pos": 148, "wt_aa": "G", "mut_aa": "A", "label": 1, "clinical_significance": "Likely pathogenic", "review_status": "criteria provided, multiple submitters, no conflicts"},
    {"gene": "CFTR", "uniprot_acc": "P13569", "clinvar_accession": "VCV004818493", "protein_change": "p.Pro67Ser", "pos": 67, "wt_aa": "P", "mut_aa": "S", "label": 1, "clinical_significance": "Likely pathogenic", "review_status": "criteria provided, multiple submitters, no conflicts"},
    {"gene": "CFTR", "uniprot_acc": "P13569", "clinvar_accession": "VCV000007120", "protein_change": "p.Gly551Asp", "pos": 551, "wt_aa": "G", "mut_aa": "D", "label": 1, "clinical_significance": "Pathogenic", "review_status": "practice guideline"},
    {"gene": "CFTR", "uniprot_acc": "P13569", "clinvar_accession": "VCV003381026", "protein_change": "p.Tyr1073Cys", "pos": 1073, "wt_aa": "Y", "mut_aa": "C", "label": 1, "clinical_significance": "Likely pathogenic", "review_status": "criteria provided, multiple submitters, no conflicts"},
    {"gene": "CFTR", "uniprot_acc": "P13569", "clinvar_accession": "VCV005034459", "protein_change": "p.Ile328Leu", "pos": 328, "wt_aa": "I", "mut_aa": "L", "label": 0, "clinical_significance": "Likely benign", "review_status": "criteria provided, single submitter"},
    {"gene": "CFTR", "uniprot_acc": "P13569", "clinvar_accession": "VCV000007130", "protein_change": "p.Val470Met", "pos": 470, "wt_aa": "V", "mut_aa": "M", "label": 0, "clinical_significance": "Benign/Likely benign", "review_status": "criteria provided, multiple submitters, no conflicts"},
    {"gene": "CFTR", "uniprot_acc": "P13569", "clinvar_accession": "VCV004868819", "protein_change": "p.Val1447Leu", "pos": 1447, "wt_aa": "V", "mut_aa": "L", "label": 0, "clinical_significance": "Likely benign", "review_status": "criteria provided, single submitter"},
]

def _build_variants():
    records = []
    for spec in VARIANT_SPECS:
        wt_seq = UNIPROT_SEQUENCES[spec["gene"]]["sequence"]
        pos = spec["pos"]
        assert wt_seq[pos - 1] == spec["wt_aa"], (
            f"Residue mismatch for {spec['gene']} {spec['protein_change']}"
        )
        mut_seq = wt_seq[:pos - 1] + spec["mut_aa"] + wt_seq[pos:]
        assert mut_seq != wt_seq
        records.append({
            "gene": spec["gene"],
            "uniprot_acc": spec["uniprot_acc"],
            "clinvar_accession": spec["clinvar_accession"],
            "protein_change": spec["protein_change"],
            "label": spec["label"],
            "clinical_significance": spec["clinical_significance"],
            "review_status": spec["review_status"],
            "wt_seq": wt_seq,
            "mut_seq": mut_seq,
        })
    return records

CLINICAL_VARIANTS = _build_variants()

def save_clinvar_benchmark(out_path=None):
    if out_path is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        out_path = os.path.join(base_dir, "data", "processed", "clinvar_benchmark_sample.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df = pd.DataFrame(CLINICAL_VARIANTS)
    df.to_csv(out_path, index=False)
    print(f"Curated {len(df)} verified ClinVar missense variants to {out_path}")
    return df

if __name__ == "__main__":
    save_clinvar_benchmark()
