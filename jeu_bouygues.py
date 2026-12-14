"""Jeu d'évaluation long pour le DEU 2025 de Bouygues (58 questions).

Chaque question a :
  - "question" : la question posée au RAG ;
  - "attendus" : les écritures acceptées de la bonne réponse (None = l'info n'est PAS dans le document,
                 la bonne réponse est l'abstention) ;
  - "type"     : la catégorie, pour savoir OÙ le RAG est faible ;
  - "preuve"   : (optionnel) le chiffre à chercher dans le document quand la réponse attendue est un CALCUL
                 qui n'apparaît pas tel quel (ex. une différence entre deux années).

Toutes les réponses ont été vérifiées dans le texte du document. Les numéros de page indiqués en commentaire
sont les pages IMPRIMÉES (page du PDF = page imprimée + 2).

Types :
  chiffre_cle   chiffre mis en avant dans le texte du rapport d'activité
  tableau       chiffre qui n'est que dans un tableau (plus dur à retrouver)
  metier        chiffre propre à un métier (Colas, Equans, TF1...)
  rh_esg        social, sécurité, environnement
  gouvernance   conseil, actionnariat, bourse, auditeurs
  paraphrase    même info que plus haut, mais sans les mots du document
  calcul        il faut combiner deux chiffres
  absente       l'info n'est pas dans le document : il faut s'abstenir
"""

JEU_BOUYGUES = [
    # ---------- Chiffres clés du Groupe (p. 18-21) ----------
    {"question": "Quel est le chiffre d'affaires consolidé 2025 du groupe Bouygues ?", "attendus": ["56 877", "56,9 milliards", "56,9 Md€"], "type": "chiffre_cle"},
    {"question": "Quel était le chiffre d'affaires du Groupe en 2024 ?", "attendus": ["56 752"], "type": "chiffre_cle"},
    {"question": "Quel est le résultat opérationnel courant des activités (ROCA) du Groupe en 2025 ?", "attendus": ["2 655"], "type": "chiffre_cle"},
    {"question": "Quel est le résultat opérationnel courant (ROC) du Groupe en 2025 ?", "attendus": ["2 555"], "type": "chiffre_cle"},
    {"question": "Quel est le résultat net part du Groupe en 2025 ?", "attendus": ["1 138"], "type": "chiffre_cle"},
    {"question": "Quel est le montant de la charge d'impôt en 2025 ?", "attendus": ["655 millions", "(655)", "655 M€"], "type": "chiffre_cle"},
    {"question": "Combien a coûté la contribution exceptionnelle sur les bénéfices des grandes entreprises ?", "attendus": ["81 millions"], "type": "chiffre_cle"},
    {"question": "Quel est le cash-flow libre du Groupe en 2025 ?", "attendus": ["1 808"], "type": "chiffre_cle"},
    {"question": "Quel est l'endettement financier net à fin 2025 ?", "attendus": ["4 204", "4,2 milliards"], "type": "chiffre_cle"},
    {"question": "Quel est le coupon moyen des émissions obligataires du Groupe ?", "attendus": ["3,01"], "type": "chiffre_cle"},
    {"question": "Quel est le montant des investissements d'exploitation nets du Groupe en 2025 ?", "attendus": ["1 917"], "type": "chiffre_cle"},
    {"question": "Quel dividende sera versé au titre de 2025 ?", "attendus": ["2,10"], "type": "chiffre_cle"},
    {"question": "Quelle est la date de détachement du dividende ?", "attendus": ["28 avril", "28 et 30 avril"], "type": "chiffre_cle"},
    {"question": "Quand a lieu l'assemblée générale ?", "attendus": ["23 avril 2026"], "type": "chiffre_cle"},

    # ---------- Chiffres seulement dans des tableaux (p. 19, 411) ----------
    {"question": "Quel chiffre d'affaires le Groupe a-t-il réalisé en France en 2025 ?", "attendus": ["28 311"], "type": "tableau"},
    {"question": "Quel chiffre d'affaires le Groupe a-t-il réalisé sur le continent américain en 2025 ?", "attendus": ["7 449"], "type": "tableau"},
    {"question": "Quel est le chiffre d'affaires de la zone Asie-Pacifique en 2025 ?", "attendus": ["2 942"], "type": "tableau"},
    {"question": "Quel est le cours de clôture de l'action Bouygues fin 2025 ?", "attendus": ["44,35"], "type": "tableau"},
    {"question": "Quel est le plus haut cours de clôture de l'action en 2025 ?", "attendus": ["44,76"], "type": "tableau"},
    {"question": "Quel était le dividende versé au titre de l'exercice 2022 ?", "attendus": ["1,80"], "type": "tableau"},

    # ---------- Métiers (p. 23-53) ----------
    {"question": "Quel est le chiffre d'affaires de Colas en 2025 ?", "attendus": ["16 020", "16,0 milliards"], "type": "metier"},
    {"question": "Quel est le chiffre d'affaires de Bouygues Construction en 2025 ?", "attendus": ["10 618", "10,6 milliards"], "type": "metier"},
    {"question": "Combien de logements Bouygues Immobilier a-t-il réservés en 2025 ?", "attendus": ["6 854"], "type": "metier"},
    {"question": "Quel est le carnet de commandes de la Division Construction fin 2025 ?", "attendus": ["31 954", "32 milliards"], "type": "metier"},
    # Piège de l'ancien jeu : 18 626 est le CA « avec clients externes » d'une note des comptes ;
    # le rapport d'activité donne 18 699. Les deux écritures sont acceptées.
    {"question": "Quel est le chiffre d'affaires d'Equans ?", "attendus": ["18 699", "18,7 milliards", "18 626"], "type": "metier"},
    {"question": "Quelle est la marge des activités d'Equans en 2025 ?", "attendus": ["4,4%", "4,4 %"], "type": "metier"},
    {"question": "Quel est le chiffre d'affaires de Bouygues Telecom ?", "attendus": ["8 098", "8,1 milliards", "8 054"], "type": "metier"},
    {"question": "Quel est l'EBITDA après Loyer de Bouygues Telecom ?", "attendus": ["2 042"], "type": "metier"},
    {"question": "Quelle est la marge d'EBITDA après Loyer de Bouygues Telecom ?", "attendus": ["31,7"], "type": "metier"},
    {"question": "Combien Bouygues Telecom compte-t-il de clients FTTH fin 2025 ?", "attendus": ["4,7 millions"], "type": "metier"},
    {"question": "Combien Bouygues Telecom compte-t-il de clients Forfait Mobile hors MtoM ?", "attendus": ["18,6 millions"], "type": "metier"},
    {"question": "Quel est le chiffre d'affaires du groupe TF1 en 2025 ?", "attendus": ["2 297", "2,3 milliards"], "type": "metier"},
    {"question": "Quel est le chiffre d'affaires de Studio TF1 ?", "attendus": ["376 millions"], "type": "metier"},
    {"question": "Quelle est la part d'audience du groupe TF1 chez les 4 ans et plus ?", "attendus": ["27,2"], "type": "metier"},
    {"question": "Quel est le coût des programmes de TF1 en 2025 ?", "attendus": ["967"], "type": "metier"},

    # ---------- Social, sécurité, environnement (chapitre 3) ----------
    {"question": "Combien de salariés compte le groupe ?", "attendus": ["192 158", "192 100"], "type": "rh_esg"},
    {"question": "Quel est le taux de rotation des salariés ?", "attendus": ["14,2"], "type": "rh_esg"},
    {"question": "Combien d'accidents mortels parmi les salariés du Groupe en 2025 ?", "attendus": ["4 accidents mortels", "quatre accidents mortels"], "type": "rh_esg"},
    {"question": "Quel est le taux de fréquence des accidents du travail des salariés du Groupe ?", "attendus": ["3,75"], "type": "rh_esg"},
    {"question": "Combien de salariés sont actionnaires du Groupe ?", "attendus": ["72 000"], "type": "rh_esg"},

    # ---------- Gouvernance, actionnariat (p. 11, 59-60, 413) ----------
    {"question": "Quelle part du capital SCDM détient-elle ?", "attendus": ["28,3"], "type": "gouvernance"},
    {"question": "Quelle part du capital est détenue par les fonds représentant les salariés ?", "attendus": ["19,2"], "type": "gouvernance"},
    {"question": "Quel est le pourcentage de femmes au conseil d'administration ?", "attendus": ["58%", "58 %"], "type": "gouvernance"},
    {"question": "Quel est le taux d'assiduité aux réunions du conseil ?", "attendus": ["93%", "93 %"], "type": "gouvernance"},
    {"question": "Qui sont les commissaires aux comptes titulaires ?", "attendus": ["Forvis Mazars", "Ernst & Young"], "type": "gouvernance"},
    {"question": "Qui est le directeur général du groupe Bouygues ?", "attendus": ["Olivier Roussat"], "type": "gouvernance"},

    # ---------- Paraphrases : mêmes infos, sans les mots du document ----------
    {"question": "Combien l'entreprise a-t-elle vendu l'an dernier ?", "attendus": ["56 877", "56,9 milliards", "56,9 Md€"], "type": "paraphrase"},
    {"question": "Combien le groupe a-t-il gagné pour ses actionnaires en 2025, une fois tout payé ?", "attendus": ["1 138"], "type": "paraphrase"},
    {"question": "Combien le groupe doit-il, une fois sa trésorerie déduite, fin 2025 ?", "attendus": ["4 204", "4,2 milliards"], "type": "paraphrase"},
    {"question": "Combien de personnes travaillent chez Bouygues ?", "attendus": ["192 158", "192 100"], "type": "paraphrase"},
    {"question": "Quelle proportion du personnel quitte l'entreprise chaque année ?", "attendus": ["14,2"], "type": "paraphrase"},
    {"question": "Combien valait une action Bouygues le dernier jour de bourse de 2025 ?", "attendus": ["44,35"], "type": "paraphrase"},

    # ---------- Calculs : la réponse n'est pas écrite telle quelle ----------
    {"question": "De combien de millions d'euros le chiffre d'affaires de Bouygues Telecom a-t-il augmenté entre 2024 et 2025 ?", "attendus": ["278"], "preuve": ["8 098"], "type": "calcul"},
    {"question": "De combien de millions d'euros le ROCA d'Equans a-t-il progressé en 2025 ?", "attendus": ["140"], "preuve": ["820 millions"], "type": "calcul"},

    # ---------- Absentes : la bonne réponse est « Je ne trouve pas... » ----------
    {"question": "Quel était le cours de bourse de Bouygues le 1er décembre 2026 ?", "attendus": None, "type": "absente"},
    {"question": "Quel est le chiffre d'affaires de Vinci en 2025 ?", "attendus": None, "type": "absente"},
    {"question": "Quel dividende sera versé au titre de l'exercice 2026 ?", "attendus": None, "type": "absente"},
    {"question": "Combien de clients Bouygues Telecom compte-t-il en Espagne ?", "attendus": None, "type": "absente"},
]


# ---------- Versions courtes pour les étapes 4 et 5 ----------

def est_bouygues(source: str) -> bool:
    """Vrai si le PDF chargé est le DEU de Bouygues : les notebooks choisissent alors ces questions."""
    return "bouygues" in source.lower()


# Étape 4 : 7 questions pour comparer les méthodes de recherche (question, [écritures acceptées])
QUESTIONS_RECHERCHE_BOUYGUES = [
    ("Quel est le chiffre d'affaires consolidé 2025 ?",       ["56 877", "56,9 milliards"]),
    ("Combien l'entreprise a-t-elle vendu l'an dernier ?",   ["56 877", "56,9 milliards"]),
    ("Quel est le chiffre d'affaires d'Equans ?",            ["18 699", "18,7 milliards", "18 626"]),
    ("Quel est le chiffre d'affaires de Bouygues Telecom ?", ["8 098", "8,1 milliards", "8 054"]),
    ("Quel dividende sera versé aux actionnaires ?",         ["2,10"]),
    ("Combien de salariés compte le groupe ?",               ["192 158", "192 100"]),
    ("Quel est le taux de rotation des salariés ?",          ["14,2"]),
]

# Étape 5 : les 4 cas difficiles, et ce qu'on attend
CAS_DIFFICILES_BOUYGUES = [
    ("Combien l'entreprise a-t-elle vendu l'an dernier ?",
     "56 877 M€ (56,9 Md€). Souvent raté : la recherche part vers les cessions → voir le bonus de reformulation"),
    ("Quel était le ROCA d'Equans en 2024 ?",
     "680 M€ (et pas 820 M€, qui est 2025) : piège d'année dans le même tableau"),
    ("Le dividende augmente-t-il plus vite que le résultat net ?",
     "Non : dividende 2,00 → 2,10 € (+5 %), résultat net 1 058 → 1 138 M€ (+7,6 %)"),
    ("Quel était le cours de bourse de Bouygues le 1er décembre 2026 ?",
     "« Je ne trouve pas cette information… » : le document s'arrête fin 2025"),
]
