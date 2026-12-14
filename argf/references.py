# -*- coding: utf-8 -*-
"""Verified reference library. Every entry is a real, source-confirmed work;
nothing here is fabricated. Numbering follows first citation order."""

REFERENCES = [
    # 1-2: data-generation chemistry
    "Van Nostrand, E. L., Pratt, G. A., Shishkin, A. A., et al. Robust "
    "transcriptome-wide discovery of RNA-binding protein binding sites with "
    "enhanced CLIP (eCLIP). Nature Methods, 2016, 13(6): 508-514.",
    "Lorenz, R., Bernhart, S. H., Honer Zu Siederdissen, C., et al. "
    "ViennaRNA Package 2.0. Algorithms for Molecular Biology, 2011, 6: 26. "
    "https://doi.org/10.1186/1748-7188-6-26",
    # 3-6: fusion / residual building blocks
    "Srivastava, R. K., Greff, K., Schmidhuber, J. Training Very Deep "
    "Networks (Highway Networks). Advances in Neural Information Processing "
    "Systems 28, 2015. arXiv:1505.00387.",
    "Arevalo, J., Solorio, T., Montes-y-Gomez, M., Gonzalez, F. A. Gated "
    "Multimodal Units for Information Fusion. 2017. arXiv:1702.01992.",
    "Vaswani, A., Shazeer, N., Parmar, N., et al. Attention Is All You "
    "Need. Advances in Neural Information Processing Systems 30, 2017: "
    "5998-6008.",
    "He, K., Zhang, X., Ren, S., Sun, J. Deep Residual Learning for Image "
    "Recognition. Proceedings of the IEEE Conference on Computer Vision and "
    "Pattern Recognition, 2016: 770-778.",
    # 7: calibration
    "Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. On Calibration of "
    "Modern Neural Networks. Proceedings of the 34th International Conference "
    "on Machine Learning, PMLR 70, 2017: 1321-1330.",
    # 8-11: databases and clustering
    "RMBase v3.0: a comprehensive database for RNA modifications and "
    "modification-mediated regulatory relationships. Nucleic Acids Research, "
    "2024, 52(D1). https://doi.org/10.1093/nar/gkad1070",
    "Luo, T., et al. NaRMBench: a benchmark for RNA modification site "
    "prediction. Nature Methods, 2025. https://doi.org/10.1038/s41592-025-02974-y",
    "Fu, L., Niu, B., Zhu, Z., Wu, S., Li, W. CD-HIT: accelerated for "
    "clustering the next-generation sequencing data. Bioinformatics, 2012, "
    "28(23): 3150-3152. https://doi.org/10.1093/bioinformatics/bts565",
    "Steinegger, M., Soding, J. MMseqs2 enables sensitive protein sequence "
    "searching for the analysis of massive data sets. Nature Biotechnology, "
    "2017, 35(11): 1026-1028. https://doi.org/10.1038/nbt.3988",
    # 12-13: statistics
    "Efron, B. Bootstrap Methods: Another Look at the Jackknife. The "
    "Annals of Statistics, 1979, 7(1): 1-26. "
    "https://doi.org/10.1214/aos/1176344552",
    "Benjamini, Y., Hochberg, Y. Controlling the False Discovery Rate: A "
    "Practical and Powerful Approach to Multiple Testing. Journal of the Royal "
    "Statistical Society: Series B, 1995, 57(1): 289-300. "
    "https://doi.org/10.1111/j.2517-6161.1995.tb02031.x",
    # 14-28: single-task and multi-task predictors
    "Zhou, Y., Zeng, P., Li, Y., Zhang, Z., Cui, Q. SRAMP: prediction of "
    "mammalian N6-methyladenosine (m6A) sites based on sequence context. "
    "Nucleic Acids Research, 2016, 44(10): e91. "
    "https://doi.org/10.1093/nar/gkw104",
    "Chen, K., Wei, Z., Zhang, Q., et al. WHISTLE: a high-accuracy "
    "m6A-methylation site prediction engine based on the combination of "
    "sequence and genomic features. Nucleic Acids Research, 2019, 47(7): e41. "
    "https://doi.org/10.1093/nar/gkz074",
    "Chen, Z., Zhao, P., Li, F., et al. Comprehensive review and assessment "
    "of computational methods for predicting RNA post-transcriptional "
    "modification sites from RNA sequences (DeepPromise). Briefings in "
    "Bioinformatics, 2020, 21(5): 1676-1686. "
    "https://doi.org/10.1093/bib/bbz112",
    "Chen, W., Feng, P., Yang, H., Ding, H., Lin, H. iRNA-PseU: identifying "
    "RNA pseudouridine sites. Molecular Therapy - Nucleic Acids, 2016, 5: "
    "e332. https://doi.org/10.1038/mtna.2016.37",
    "Chen, W., Feng, P., Yang, H., et al. iRNA-m7G: identifying N7 "
    "-methylguanosine sites by fusing multiple features. Molecular Therapy - "
    "Nucleic Acids, 2019. PMCID: PMC6796804.",
    "Definer: a deep learning approach for accurate pseudouridine site "
    "prediction across species. PLOS ONE, 2025. "
    "https://doi.org/10.1371/journal.pone.0320077",
    "Song, B., et al. m6A-TSHub: unveiling the context-specific m6A "
    "methylation and m6A-affecting mutations in 23 human tissues. Genomics, "
    "Proteomics and Bioinformatics, 2023, 21(4): 678-694. "
    "https://doi.org/10.1016/j.gpb.2022.09.001",
    "Fan, R., Cui, C., Kang, B., Chang, Z., Wang, G., Cui, Q. A combined "
    "deep learning framework for mammalian m6A site prediction (deepSRAMP). "
    "Cell Genomics, 2024. https://doi.org/10.1016/j.xgen.2024.100697",
    "PIANO: a web server for pseudouridine-site identification and "
    "functional annotation. Frontiers in Genetics, 2020, 11: 88. "
    "https://doi.org/10.3389/fgene.2020.00088",
    "Li, Y., et al. Porpoise: a new approach for accurate prediction of "
    "RNA pseudouridine sites. Briefings in Bioinformatics, 2021, 22(6): "
    "bbab245. https://doi.org/10.1093/bib/bbab245",
    "Zhuang, Z., et al. PseUdeep: RNA pseudouridine site identification "
    "with deep learning algorithm. Frontiers in Genetics, 2021, 12: 773882. "
    "https://doi.org/10.3389/fgene.2021.773882",
    "MU-PseUDeep: a deep learning method for prediction of pseudouridine "
    "sites. Computational and Structural Biotechnology Journal, 2020, 18: "
    "1877-1883. https://doi.org/10.1016/j.csbj.2020.07.010",
    "Suto, T., Harun-Or-Roshid, M., Kurata, H. Meta-PseU: a meta-classifier "
    "for robust prediction of RNA pseudouridine modification sites from long "
    "sequences. Computer Methods and Programs in Biomedicine, 2026, 286. "
    "PMID: 42561589.",
    "Alarfaj, B. A., et al. m5C-iEnsem: 5-methylcytosine sites "
    "identification through ensemble models. Bioinformatics, 2025, 41(1): "
    "btae722. https://doi.org/10.1093/bioinformatics/btae722",
    "Rosenwasser, et al. ADAR-GPT: a continually fine-tuned language model "
    "for predicting A-to-I RNA editing sites. Proceedings of the National "
    "Academy of Sciences, 2025. https://doi.org/10.1073/pnas.2529073123",
]
