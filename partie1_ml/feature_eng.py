"""Transformateur de features métier pour le modèle de churn assurance.

Défini dans un module séparé (et non dans le notebook) pour que model.joblib
puisse être rechargé en production avec un simple `import churn_features`.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

CAT_COLS = ["situation_familiale", "profession", "region", "produit_principal",
            "niveau_couverture", "canal_souscription"]


class ChurnFeatureBuilder(BaseEstimator, TransformerMixin):
    """Nettoyage + feature engineering, appris uniquement sur le train.

    - impute score_satisfaction et nb_appels_support_12m par la médiane du train
      et ajoute un indicateur de valeur manquante ;
    - plafonne montant_sinistres_eur au quantile `cap_quantile` du train ;
    - corrige les incohérences nb_sinistres_12m == 0 & montant > 0 ;
    - crée les features métier.
    """

    def __init__(self, cap_quantile=0.99, reference_date=None):
        self.cap_quantile = cap_quantile
        self.reference_date = reference_date

    def fit(self, X, y=None):
        X = X.copy()
        self.median_satisfaction_ = float(X["score_satisfaction"].median())
        self.median_appels_ = float(X["nb_appels_support_12m"].median())
        self.cap_montant_ = float(X["montant_sinistres_eur"].quantile(self.cap_quantile))
        if self.reference_date is None:
            self.reference_date_ = pd.to_datetime(X["date_derniere_interaction"]).max() + pd.Timedelta(days=1)
        else:
            self.reference_date_ = pd.Timestamp(self.reference_date)
        return self

    def transform(self, X):
        X = X.copy()
        # --- Valeurs manquantes -------------------------------------------------
        X["satisfaction_manquante"] = X["score_satisfaction"].isna().astype(int)
        X["appels_manquants"] = X["nb_appels_support_12m"].isna().astype(int)
        X["score_satisfaction"] = X["score_satisfaction"].fillna(self.median_satisfaction_)
        X["nb_appels_support_12m"] = X["nb_appels_support_12m"].fillna(self.median_appels_)

        # --- Incohérence : montant > 0 sans sinistre déclaré -> 1 sinistre -------
        incoherent = (X["nb_sinistres_12m"] == 0) & (X["montant_sinistres_eur"] > 0)
        X.loc[incoherent, "nb_sinistres_12m"] = 1

        # --- Outliers montant : winsorisation au p99 du train --------------------
        X["montant_sinistres_eur"] = X["montant_sinistres_eur"].clip(upper=self.cap_montant_)
        X["log_montant_sinistres"] = np.log1p(X["montant_sinistres_eur"])

        # --- Features métier ----------------------------------------------------
        anciennete_12m = X["anciennete_mois"] / 12
        prime_12m = X["prime_mensuelle_eur"] * 12
        # 1. Fréquence de sinistres rapportée à l'ancienneté
        X["ratio_sinistres_anciennete"] = X["nb_sinistres_12m"] / anciennete_12m
        # 2. Coût moyen par sinistre (0 si aucun sinistre)
        X["cout_moyen_sinistre"] = np.where(X["nb_sinistres_12m"] > 0,
                                            X["montant_sinistres_eur"] / X["nb_sinistres_12m"].clip(lower=1), 0.0)
        # 3. Ratio sinistres / primes sur 12 mois (S/P, « loss ratio »)
        X["ratio_sinistres_primes"] = X["montant_sinistres_eur"] / prime_12m
        # 4. Rentabilité estimée du contrat (primes cumulées - sinistres 12m)
        X["rentabilite_estimee"] = X["prime_mensuelle_eur"] * X["anciennete_mois"] - X["montant_sinistres_eur"]
        # 5. Jours depuis la dernière interaction
        X["jours_depuis_interaction"] = (self.reference_date_ - pd.to_datetime(X["date_derniere_interaction"])).dt.days
        # 6. Score de risque composite (pondérations fixes, non apprises -> pas de fuite)
        
        # max_retard_paiement_nb = X["retard_paiement_nb"].max()
        # max_score_satisfaction = X["score_satisfaction"].max()-1
        # max_nb_appels_support_12m = X["nb_appels_support_12m"].max()


        X["score_risque_composite"] = (
            (5 - X["score_satisfaction"]) / 4 #max_score_satisfaction
            + X["retard_paiement_nb"] / 3 #max_retard_paiement_nb
            + X["resiliation_anterieure"]
            + X["nb_appels_support_12m"] / 5 #max_nb_appels_support_12m
        ) / 4
        # 7. Insatisfaction combinée à des sollicitations du support
        X["insatisfait_et_sollicite"] = ((X["score_satisfaction"] <= 2) & (X["nb_appels_support_12m"] >= 2)).astype(int)

        return X.drop(columns=["client_id", "date_souscription", "date_derniere_interaction", "churned"],
                      errors="ignore")
