import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class MDPHDROMCOMAnalyzer:
    def __init__(self, territoire_name):
        self.territoire = territoire_name
        self.colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#F9A602', '#6A0572', 
                      '#AB83A1', '#5CAB7D', '#2A9D8F', '#E76F51', '#264653']
        
        self.start_year = 2005  # Date de création des MDPH
        self.end_year = 2025
        
        # Configuration spécifique à chaque territoire
        self.config = self._get_territoire_config()
        
    def _get_territoire_config(self):
        """Retourne la configuration spécifique pour chaque MDPH des DROM-COM"""
        configs = {
            # DROM
            "Guadeloupe": {
                "population_base": 380000,
                "budget_base": 45,
                "beneficiaires_base": 25000,
                "type": "DROM",
                "specificites": ["vieillissement_population", "maladies_chroniques", "accessibilité_insulaire", "chomage_eleve"]
            },
            "Martinique": {
                "population_base": 360000,
                "budget_base": 42,
                "beneficiaires_base": 23000,
                "type": "DROM",
                "specificites": ["dependance", "handicaps_psychiques", "transport_adapté", "vieillissement"]
            },
            "Guyane": {
                "population_base": 290000,
                "budget_base": 38,
                "beneficiaires_base": 18000,
                "type": "DROM",
                "specificites": ["jeunesse_population", "zones_reculees", "multilinguisme", "orpaillage_illegal", "forte_croissance_demographique"]
            },
            "La Réunion": {
                "population_base": 860000,
                "budget_base": 85,
                "beneficiaires_base": 52000,
                "type": "DROM",
                "specificites": ["diabète", "handicaps_moteurs", "forte_demande", "numerique", "precarite"]
            },
            "Mayotte": {
                "population_base": 256000,
                "budget_base": 28,
                "beneficiaires_base": 15000,
                "type": "DROM",
                "specificites": ["jeunesse_extreme", "precarite", "illettrisme", "traditions_culturelles", "forte_croissance"]
            },
            
            # COM
            "Saint-Martin": {
                "population_base": 35000,
                "budget_base": 12,
                "beneficiaires_base": 2200,
                "type": "COM",
                "specificites": ["touristique", "multiculturel", "cyclones", "petite_structure", "apres_ouragans"]
            },
            "Saint-Barthélemy": {
                "population_base": 9800,
                "budget_base": 8,
                "beneficiaires_base": 600,
                "type": "COM",
                "specificites": ["vieillissante", "luxe", "isolement", "ressources_limitees", "tourisme_haut_gamme"]
            },
            "Saint-Pierre-et-Miquelon": {
                "population_base": 6000,
                "budget_base": 6,
                "beneficiaires_base": 400,
                "type": "COM",
                "specificites": ["climat_rigoureux", "isolement_extreme", "peche", "vieillissement", "enclavement"]
            },
            "Wallis-et-Futuna": {
                "population_base": 11500,
                "budget_base": 9,
                "beneficiaires_base": 700,
                "type": "COM",
                "specificites": ["traditions_coutumieres", "isolement_pacifique", "jeunesse", "dependance_economique", "double_souverainete"]
            },
            "Polynésie française": {
                "population_base": 280000,
                "budget_base": 35,
                "beneficiaires_base": 17000,
                "type": "POM",
                "specificites": ["archipel_dispersé", "tourisme", "nucleaire", "autonomie", "iles_eloignees"]
            },
            "Nouvelle-Calédonie": {
                "population_base": 269000,
                "budget_base": 40,
                "beneficiaires_base": 16000,
                "type": "POM",
                "specificites": ["autonomie_avancee", "nickel", "diversite_culturelle", "referendum", "mineurs_handicapes"]
            },
            
            # TOM
            "Terres australes et antarctiques françaises": {
                "population_base": 200,
                "budget_base": 2,
                "beneficiaires_base": 20,
                "type": "TAAF",
                "specificites": ["recherche_scientifique", "environnement_extreme", "pas_population_civile", "logistique_complexe"]
            },
            
            # Configuration par défaut
            "default": {
                "population_base": 200000,
                "budget_base": 25,
                "beneficiaires_base": 12000,
                "type": "DROM",
                "specificites": ["handicaps_divers", "accompagnement_scolaire", "insertion_professionnelle"]
            }
        }
        
        return configs.get(self.territoire, configs["default"])
    
    def generate_mdph_data(self):
        """Génère des données pour la MDPH"""
        print(f"🏛️ Génération des données MDPH pour {self.territoire}...")
        
        # Créer une base de données annuelle
        dates = pd.date_range(start=f'{self.start_year}-01-01', 
                             end=f'{self.end_year}-12-31', freq='Y')
        
        data = {'Annee': [date.year for date in dates]}
        
        # Données démographiques et bénéficiaires
        data['Population_Territoire'] = self._simulate_population(dates)
        data['Beneficiaires_Total'] = self._simulate_beneficiaries(dates)
        data['Demandes_Deposees'] = self._simulate_requests(dates)
        data['Decisions_Rendues'] = self._simulate_decisions(dates)
        
        # Données par type de handicap
        data['Handicap_Moteur'] = self._simulate_motor_disability(dates)
        data['Handicap_Psychique'] = self._simulate_psychiatric_disability(dates)
        data['Handicap_Mental'] = self._simulate_mental_disability(dates)
        data['Handicap_Visuel'] = self._simulate_visual_disability(dates)
        data['Handicap_Auditif'] = self._simulate_hearing_disability(dates)
        data['Polyhandicap'] = self._simulate_multiple_disability(dates)
        data['Troubles_Cognitifs'] = self._simulate_cognitive_disability(dates)
        data['Maladies_Rares'] = self._simulate_rare_diseases(dates)
        
        # Budget et financement
        data['Budget_Total'] = self._simulate_total_budget(dates)
        data['Subventions_Etat'] = self._simulate_state_grants(dates)
        data['Contribution_Departement'] = self._simulate_department_contribution(dates)
        data['Contribution_Collectivite'] = self._simulate_collectivity_contribution(dates)
        data['Autres_Financements'] = self._simulate_other_funding(dates)
        
        # Dépenses
        data['Depenses_Total'] = self._simulate_total_expenses(dates)
        data['Prestations_Versees'] = self._simulate_benefits_payments(dates)
        data['Fonctionnement'] = self._simulate_operating_costs(dates)
        data['Personnel'] = self._simulate_staff_costs(dates)
        data['Investissement'] = self._simulate_investment(dates)
        data['Transport_Adapte'] = self._simulate_adapted_transport(dates)
        data['Accessibilite'] = self._simulate_accessibility(dates)
        
        # Indicateurs de performance
        data['Taux_Couverture'] = self._simulate_coverage_rate(dates)
        data['Delai_Traitement_Moyen'] = self._simulate_processing_time(dates)
        data['Taux_Satisfaction'] = self._simulate_satisfaction_rate(dates)
        data['Taux_Recours'] = self._simulate_appeal_rate(dates)
        data['Taux_Insertion_Professionnelle'] = self._simulate_employment_rate(dates)
        data['Taux_Scolarisation'] = self._simulate_schooling_rate(dates)
        
        # Prestations spécifiques
        data['AAH_Versees'] = self._simulate_aah_payments(dates)
        data['PCH_Versees'] = self._simulate_pch_payments(dates)
        data['ACE_Versees'] = self._simulate_ace_payments(dates)
        data['MDA_Versees'] = self._simulate_mda_payments(dates)
        data['AEEH_Versees'] = self._simulate_aeeh_payments(dates)
        
        df = pd.DataFrame(data)
        
        # Ajouter des tendances spécifiques aux MDPH des DROM-COM
        self._add_mdph_trends(df)
        
        return df

    def _simulate_decisions(self, dates):
        """Simule le nombre de décisions rendues"""
        base_decisions = self.config["beneficiaires_base"] * 1.1
        
        decisions = []
        for i, date in enumerate(dates):
            year = date.year
            
            # Amélioration progressive de l'efficacité
            efficiency = 1 + 0.02 * i
            
            # Effet des plans de simplification
            if year >= 2016:
                simplification_effect = 1.1
            else:
                simplification_effect = 1.0
                
            noise = np.random.normal(1, 0.07)
            decisions.append(base_decisions * efficiency * simplification_effect * noise)
        
        return decisions

    def _simulate_motor_disability(self, dates):
        """Simule les handicaps moteurs"""
        base_motor = self.config["beneficiaires_base"] * 0.25
        
        motor = []
        for i, date in enumerate(dates):
            year = date.year
            growth = 1 + 0.015 * i
            noise = np.random.normal(1, 0.05)
            motor.append(base_motor * growth * noise)
        
        return motor

    def _simulate_psychiatric_disability(self, dates):
        """Simule les handicaps psychiques"""
        base_psychiatric = self.config["beneficiaires_base"] * 0.18
        
        psychiatric = []
        for i, date in enumerate(dates):
            year = date.year
            # Meilleure reconnaissance des handicaps psychiques
            if year >= 2012:
                recognition_effect = 1 + 0.01 * (year - 2012)
            else:
                recognition_effect = 1
                
            growth = 1 + 0.02 * i
            noise = np.random.normal(1, 0.06)
            psychiatric.append(base_psychiatric * growth * recognition_effect * noise)
        
        return psychiatric

    def _simulate_mental_disability(self, dates):
        """Simule les handicaps mentaux"""
        base_mental = self.config["beneficiaires_base"] * 0.12
        
        mental = []
        for i, date in enumerate(dates):
            growth = 1 + 0.01 * i
            noise = np.random.normal(1, 0.04)
            mental.append(base_mental * growth * noise)
        
        return mental

    def _simulate_visual_disability(self, dates):
        """Simule les handicaps visuels"""
        base_visual = self.config["beneficiaires_base"] * 0.08
        
        visual = []
        for i, date in enumerate(dates):
            growth = 1 + 0.008 * i
            noise = np.random.normal(1, 0.04)
            visual.append(base_visual * growth * noise)
        
        return visual

    def _simulate_hearing_disability(self, dates):
        """Simule les handicaps auditifs"""
        base_hearing = self.config["beneficiaires_base"] * 0.07
        
        hearing = []
        for i, date in enumerate(dates):
            growth = 1 + 0.009 * i
            noise = np.random.normal(1, 0.04)
            hearing.append(base_hearing * growth * noise)
        
        return hearing

    def _simulate_multiple_disability(self, dates):
        """Simule les polyhandicaps"""
        base_multiple = self.config["beneficiaires_base"] * 0.05
        
        multiple = []
        for i, date in enumerate(dates):
            year = date.year
            # Meilleure identification des polyhandicaps
            if year >= 2014:
                identification_effect = 1 + 0.012 * (year - 2014)
            else:
                identification_effect = 1
                
            growth = 1 + 0.015 * i
            noise = np.random.normal(1, 0.05)
            multiple.append(base_multiple * growth * identification_effect * noise)
        
        return multiple

    def _simulate_total_budget(self, dates):
        """Simule le budget total"""
        base_budget = self.config["budget_base"]
        
        budget = []
        for i, date in enumerate(dates):
            year = date.year
            
            # Croissance du budget
            growth = 1 + 0.035 * i
            
            # Effet des stratégies nationales
            if year >= 2023:
                national_strategy_effect = 1.1
            else:
                national_strategy_effect = 1.0
                
            noise = np.random.normal(1, 0.08)
            budget.append(base_budget * growth * national_strategy_effect * noise)
        
        return budget

    def _simulate_state_grants(self, dates):
        """Simule les subventions de l'État"""
        base_grants = self.config["budget_base"] * 0.6
        
        grants = []
        for i, date in enumerate(dates):
            year = date.year
            
            growth = 1 + 0.03 * i
            
            # Renforcement des subventions pour les Outre-Mer
            if year >= 2020:
                outremer_effect = 1.08
            else:
                outremer_effect = 1.0
                
            noise = np.random.normal(1, 0.07)
            grants.append(base_grants * growth * outremer_effect * noise)
        
        return grants

    def _simulate_department_contribution(self, dates):
        """Simule la contribution du département"""
        base_contribution = self.config["budget_base"] * 0.3
        
        contribution = []
        for i, date in enumerate(dates):
            growth = 1 + 0.025 * i
            noise = np.random.normal(1, 0.09)
            contribution.append(base_contribution * growth * noise)
        
        return contribution

    def _simulate_other_funding(self, dates):
        """Simule les autres financements"""
        base_other = self.config["budget_base"] * 0.1
        
        other = []
        for i, date in enumerate(dates):
            growth = 1 + 0.02 * i
            noise = np.random.normal(1, 0.12)
            other.append(base_other * growth * noise)
        
        return other

    def _simulate_total_expenses(self, dates):
        """Simule les dépenses totales"""
        base_expenses = self.config["budget_base"] * 0.95
        
        expenses = []
        for i, date in enumerate(dates):
            growth = 1 + 0.034 * i
            noise = np.random.normal(1, 0.06)
            expenses.append(base_expenses * growth * noise)
        
        return expenses

    def _simulate_benefits_payments(self, dates):
        """Simule les prestations versées"""
        base_benefits = self.config["budget_base"] * 0.65
        
        benefits = []
        for i, date in enumerate(dates):
            growth = 1 + 0.036 * i
            noise = np.random.normal(1, 0.05)
            benefits.append(base_benefits * growth * noise)
        
        return benefits

    def _simulate_operating_costs(self, dates):
        """Simule les coûts de fonctionnement"""
        base_operating = self.config["budget_base"] * 0.15
        
        operating = []
        for i, date in enumerate(dates):
            growth = 1 + 0.025 * i
            noise = np.random.normal(1, 0.08)
            operating.append(base_operating * growth * noise)
        
        return operating

    def _simulate_staff_costs(self, dates):
        """Simule les coûts de personnel"""
        base_staff = self.config["budget_base"] * 0.12
        
        staff = []
        for i, date in enumerate(dates):
            growth = 1 + 0.028 * i
            noise = np.random.normal(1, 0.06)
            staff.append(base_staff * growth * noise)
        
        return staff

    def _simulate_investment(self, dates):
        """Simule les investissements"""
        base_investment = self.config["budget_base"] * 0.08
        
        investment = []
        for i, date in enumerate(dates):
            year = date.year
            
            # Plans d'investissement cycliques
            if year in [2008, 2015, 2022]:
                plan_effect = 1.5
            else:
                plan_effect = 1.0
                
            growth = 1 + 0.02 * i
            noise = np.random.normal(1, 0.15)
            investment.append(base_investment * growth * plan_effect * noise)
        
        return investment

    def _simulate_coverage_rate(self, dates):
        """Simule le taux de couverture"""
        rates = []
        for i, date in enumerate(dates):
            if self.territoire in ["Mayotte", "Guyane"]:
                base_rate = 0.65  # Taux initial plus faible
            elif self.territoire in ["Saint-Martin", "Saint-Barthélemy"]:
                base_rate = 0.75  # Taux modéré
            else:
                base_rate = 0.82  # Taux initial bon
                
            year = date.year
            if year >= 2010:
                improvement = 1 + 0.006 * (year - 2010)
            else:
                improvement = 1
                
            noise = np.random.normal(1, 0.04)
            rates.append(base_rate * improvement * noise)
        
        return rates

    def _simulate_processing_time(self, dates):
        """Simule le délai de traitement moyen (en jours)"""
        times = []
        for i, date in enumerate(dates):
            if self.territoire in ["Guyane", "Mayotte"]:
                base_time = 120  # Délais initiaux plus longs
            elif self.config["type"] in ["COM", "POM"]:
                base_time = 100  # Délais moyens
            else:
                base_time = 85   # Délais initiaux
                
            year = date.year
            if year >= 2016:
                improvement = 1 - 0.008 * (year - 2016)
            else:
                improvement = 1
                
            noise = np.random.normal(1, 0.08)
            times.append(base_time * improvement * noise)
        
        return times

    def _simulate_satisfaction_rate(self, dates):
        """Simule le taux de satisfaction"""
        rates = []
        for i, date in enumerate(dates):
            if self.territoire in ["Mayotte", "Guyane"]:
                base_rate = 0.72  # Taux initial plus faible
            else:
                base_rate = 0.78  # Taux initial
                
            year = date.year
            if year >= 2015:
                improvement = 1 + 0.005 * (year - 2015)
            else:
                improvement = 1
                
            noise = np.random.normal(1, 0.03)
            rates.append(base_rate * improvement * noise)
        
        return rates

    def _simulate_appeal_rate(self, dates):
        """Simule le taux de recours"""
        rates = []
        for i, date in enumerate(dates):
            if self.territoire in ["Mayotte", "Guyane"]:
                base_rate = 0.12  # Taux initial plus élevé
            else:
                base_rate = 0.08  # Taux initial
                
            year = date.year
            if year >= 2018:
                improvement = 1 - 0.01 * (year - 2018)
            else:
                improvement = 1
                
            noise = np.random.normal(1, 0.05)
            rates.append(base_rate * improvement * noise)
        
        return rates

    def _simulate_aah_payments(self, dates):
        """Simule les versements d'AAH"""
        base_aah = self.config["budget_base"] * 0.25
        
        aah = []
        for i, date in enumerate(dates):
            growth = 1 + 0.03 * i
            noise = np.random.normal(1, 0.05)
            aah.append(base_aah * growth * noise)
        
        return aah

    def _simulate_pch_payments(self, dates):
        """Simule les versements de PCH"""
        base_pch = self.config["budget_base"] * 0.18
        
        pch = []
        for i, date in enumerate(dates):
            year = date.year
            
            # Développement progressif de la PCH
            if year >= 2006:
                development = 1 + 0.02 * (year - 2006)
            else:
                development = 1
                
            growth = 1 + 0.035 * i
            noise = np.random.normal(1, 0.07)
            pch.append(base_pch * growth * development * noise)
        
        return pch

    def _simulate_ace_payments(self, dates):
        """Simule les versements d'ACE"""
        base_ace = self.config["budget_base"] * 0.08
        
        ace = []
        for i, date in enumerate(dates):
            growth = 1 + 0.025 * i
            noise = np.random.normal(1, 0.06)
            ace.append(base_ace * growth * noise)
        
        return ace

    def _simulate_mda_payments(self, dates):
        """Simule les versements de MDA"""
        base_mda = self.config["budget_base"] * 0.05
        
        mda = []
        for i, date in enumerate(dates):
            growth = 1 + 0.02 * i
            noise = np.random.normal(1, 0.08)
            mda.append(base_mda * growth * noise)
        
        return mda

    def _simulate_population(self, dates):
        """Simule la population du territoire"""
        base_population = self.config["population_base"]
        
        population = []
        for i, date in enumerate(dates):
            # Croissance démographique spécifique aux DROM-COM
            if self.territoire in ["Guyane", "Mayotte"]:
                growth_rate = 0.028  # Forte croissance
            elif self.territoire in ["Saint-Martin", "Saint-Barthélemy", "Polynésie française"]:
                growth_rate = 0.012  # Croissance modérée
            elif self.territoire in ["Wallis-et-Futuna", "Saint-Pierre-et-Miquelon"]:
                growth_rate = -0.005  # Décroissance
            elif self.territoire == "Nouvelle-Calédonie":
                growth_rate = 0.015  # Croissance stable
            else:
                growth_rate = 0.008  # Croissance stable pour les autres
                
            growth = 1 + growth_rate * i
            population.append(base_population * growth)
        
        return population
    
    def _simulate_beneficiaries(self, dates):
        """Simule le nombre total de bénéficiaires"""
        base_beneficiaries = self.config["beneficiaires_base"]
        
        beneficiaries = []
        for i, date in enumerate(dates):
            # Augmentation plus forte de la prévalence du handicap dans les DROM
            if self.territoire in ["Mayotte", "Guyane"]:
                growth_rate = 0.045  # Très forte haise
            elif self.territoire in ["La Réunion", "Guadeloupe", "Martinique"]:
                growth_rate = 0.038  # Forte hausse
            else:
                growth_rate = 0.032  # Hausse modérée
                
            year = date.year
            if year >= 2010:
                # Effet de la meilleure détection
                detection_effect = 1 + 0.012 * (year - 2010)
            else:
                detection_effect = 1
                
            growth = 1 + growth_rate * i
            beneficiaries.append(base_beneficiaries * growth * detection_effect)
        
        return beneficiaries
    
    def _simulate_requests(self, dates):
        """Simule le nombre de demandes déposées"""
        base_requests = self.config["beneficiaires_base"] * 1.2
        
        requests = []
        for i, date in enumerate(dates):
            year = date.year
            
            # Augmentation continue due à la sensibilisation
            growth = 1 + 0.04 * i
            
            # Pic après des campagnes de communication
            if year in [2006, 2011, 2016, 2021]:
                campaign_effect = 1.3
            else:
                campaign_effect = 1.0
                
            # Effet spécifique pour les COM très isolés
            if self.config["type"] in ["COM", "TAAF"]:
                isolation_effect = 0.85  # Moins de demandes dues à l'isolement
            else:
                isolation_effect = 1.0
                
            noise = np.random.normal(1, 0.08)
            requests.append(base_requests * growth * campaign_effect * isolation_effect * noise)
        
        return requests
    
    def _simulate_cognitive_disability(self, dates):
        """Simule les troubles cognitifs (spécifique aux DOM)"""
        base_cognitive = self.config["beneficiaires_base"] * 0.08
        
        cognitive = []
        for i, date in enumerate(dates):
            year = date.year
            # Meilleure reconnaissance des troubles cognitifs
            if year >= 2015:
                recognition_effect = 1 + 0.015 * (year - 2015)
            else:
                recognition_effect = 1
                
            growth = 1 + 0.03 * i
            cognitive.append(base_cognitive * growth * recognition_effect)
        
        return cognitive
    
    def _simulate_rare_diseases(self, dates):
        """Simule les maladies rares"""
        base_rare = self.config["beneficiaires_base"] * 0.05
        
        rare = []
        for i, date in enumerate(dates):
            year = date.year
            # Meilleure identification des maladies rares
            if year >= 2018:
                identification_effect = 1 + 0.02 * (year - 2018)
            else:
                identification_effect = 1
                
            growth = 1 + 0.025 * i
            rare.append(base_rare * growth * identification_effect)
        
        return rare
    
    def _simulate_collectivity_contribution(self, dates):
        """Simule la contribution des collectivités (pour COM et POM)"""
        if self.config["type"] in ["DROM"]:
            base_contribution = 0
        else:
            base_contribution = self.config["budget_base"] * 0.25
        
        contribution = []
        for i, date in enumerate(dates):
            if base_contribution == 0:
                contribution.append(0)
            else:
                year = date.year
                growth = 1 + 0.015 * i
                noise = np.random.normal(1, 0.08)
                contribution.append(base_contribution * growth * noise)
        
        return contribution
    
    def _simulate_adapted_transport(self, dates):
        """Simule les dépenses de transport adapté"""
        base_transport = self.config["budget_base"] * 0.04
        
        transport = []
        for i, date in enumerate(dates):
            # Besoins plus importants dans les territoires insulaires
            if self.config["type"] in ["COM", "DROM"]:
                isolation_effect = 1.4
            else:
                isolation_effect = 1.0
                
            growth = 1 + 0.025 * i
            noise = np.random.normal(1, 0.09)
            transport.append(base_transport * growth * isolation_effect * noise)
        
        return transport
    
    def _simulate_accessibility(self, dates):
        """Simule les dépenses d'accessibilité"""
        base_access = self.config["budget_base"] * 0.03
        
        access = []
        for i, date in enumerate(dates):
            year = date.year
            # Plans d'accessibilité renforcés
            if year in [2008, 2015, 2022]:
                plan_effect = 1.8
            else:
                plan_effect = 1.0
                
            growth = 1 + 0.022 * i
            noise = np.random.normal(1, 0.12)
            access.append(base_access * growth * plan_effect * noise)
        
        return access
    
    def _simulate_employment_rate(self, dates):
        """Simule le taux d'insertion professionnelle"""
        rates = []
        for i, date in enumerate(dates):
            if self.territoire in ["Mayotte", "Guyane"]:
                base_rate = 0.18  # Taux initial très faible
            elif self.territoire in ["La Réunion", "Guadeloupe", "Martinique"]:
                base_rate = 0.22  # Taux initial faible
            else:
                base_rate = 0.28  # Taux initial modéré
                
            year = date.year
            if year >= 2010:
                improvement = 1 + 0.015 * (year - 2010)
            else:
                improvement = 1
                
            noise = np.random.normal(1, 0.05)
            rates.append(base_rate * improvement * noise)
        
        return rates
    
    def _simulate_schooling_rate(self, dates):
        """Simule le taux de scolarisation"""
        rates = []
        for i, date in enumerate(dates):
            if self.territoire in ["Mayotte", "Guyane"]:
                base_rate = 0.75  # Taux initial plus faible
            else:
                base_rate = 0.85  # Taux initial
                
            year = date.year
            if year >= 2008:
                improvement = 1 + 0.008 * (year - 2008)
            else:
                improvement = 1
                
            noise = np.random.normal(1, 0.03)
            rates.append(base_rate * improvement * noise)
        
        return rates
    
    def _simulate_aeeh_payments(self, dates):
        """Simule les versements d'AEEH"""
        base_aeeh = self.config["budget_base"] * 0.15
        
        aeeh = []
        for i, date in enumerate(dates):
            year = date.year
            
            # Développement de l'AEEH
            if year >= 2006:
                development = 1 + 0.025 * (year - 2006)
            else:
                development = 1
                
            growth = 1 + 0.028 * i
            noise = np.random.normal(1, 0.06)
            aeeh.append(base_aeeh * growth * development * noise)
        
        return aeeh

    def _add_mdph_trends(self, df):
        """Ajoute des tendances réalistes pour les MDPH des DROM-COM"""
        for i, row in df.iterrows():
            year = row['Annee']
            
            # Mise en place des MDPH (2005-2006)
            if 2005 <= year <= 2006:
                df.loc[i, 'Budget_Total'] *= 0.9  # Démarrage progressif
                df.loc[i, 'Personnel'] *= 0.8
            
            # Loi handicap 2005 - mise en œuvre (2007-2010)
            if 2007 <= year <= 2010:
                df.loc[i, 'Subventions_Etat'] *= 1.15
                df.loc[i, 'Beneficiaires_Total'] *= 1.1
            
            # Crise économique (2009-2010) - impact modéré
            if 2009 <= year <= 2010:
                df.loc[i, 'Contribution_Departement'] *= 0.95
                df.loc[i, 'Investissement'] *= 0.8
            
            # Développement de la PCH (2011-2015)
            elif 2011 <= year <= 2015:
                df.loc[i, 'PCH_Versees'] *= 1.25
                df.loc[i, 'Taux_Couverture'] *= 1.05
            
            # Plans de simplification (2016-2018)
            if 2016 <= year <= 2018:
                df.loc[i, 'Delai_Traitement_Moyen'] *= 0.85
                df.loc[i, 'Taux_Satisfaction'] *= 1.08
            
            # Ouragan Irma à Saint-Martin (2017)
            if year == 2017 and self.territoire == "Saint-Martin":
                df.loc[i, 'Budget_Total'] *= 1.35
                df.loc[i, 'Handicap_Moteur'] *= 1.2
                df.loc[i, 'Handicap_Psychique'] *= 1.3
            
            # Crise COVID-19 (2020-2021)
            if 2020 <= year <= 2021:
                if year == 2020:
                    df.loc[i, 'Demandes_Deposees'] *= 0.85
                    df.loc[i, 'Delai_Traitement_Moyen'] *= 1.2
                    # Impact plus fort dans les COM isolés
                    if self.config["type"] in ["COM", "POM"]:
                        df.loc[i, 'Demandes_Deposees'] *= 0.75
                else:
                    df.loc[i, 'Demandes_Deposees'] *= 1.15  # Rebond
            
            # Stratégie nationale handicap 2023-2025 - renforcée pour les OUTRE-MER
            if year >= 2023:
                df.loc[i, 'Subventions_Etat'] *= 1.12
                df.loc[i, 'Taux_Couverture'] *= 1.06
                df.loc[i, 'Taux_Satisfaction'] *= 1.04
                # Effet supplémentaire pour les territoires prioritaires
                if self.territoire in ["Mayotte", "Guyane", "Saint-Martin"]:
                    df.loc[i, 'Subventions_Etat'] *= 1.08
                    df.loc[i, 'Transport_Adapte'] *= 1.2

    def create_mdph_analysis(self, df):
        """Crée une analyse complète de la MDPH"""
        plt.style.use('seaborn-v0_8')
        fig = plt.figure(figsize=(20, 24))
        
        # 1. Évolution des bénéficiaires et demandes
        ax1 = plt.subplot(4, 2, 1)
        self._plot_beneficiaries_evolution(df, ax1)
        
        # 2. Répartition des types de handicap
        ax2 = plt.subplot(4, 2, 2)
        self._plot_disability_types(df, ax2)
        
        # 3. Budget et financement
        ax3 = plt.subplot(4, 2, 3)
        self._plot_budget_structure(df, ax3)
        
        # 4. Prestations versées
        ax4 = plt.subplot(4, 2, 4)
        self._plot_benefits_payments(df, ax4)
        
        # 5. Indicateurs de performance
        ax5 = plt.subplot(4, 2, 5)
        self._plot_performance_indicators(df, ax5)
        
        # 6. Délais et satisfaction
        ax6 = plt.subplot(4, 2, 6)
        self._plot_processing_quality(df, ax6)
        
        # 7. Évolution des prestations
        ax7 = plt.subplot(4, 2, 7)
        self._plot_benefits_evolution(df, ax7)
        
        # 8. Couverture et insertion
        ax8 = plt.subplot(4, 2, 8)
        self._plot_social_indicators(df, ax8)
        
        plt.suptitle(f'Analyse de la MDPH de {self.territoire} ({self.start_year}-{self.end_year}) - {self.config["type"]}', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'MDPH_{self.territoire}_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Générer les insights
        self._generate_mdph_insights(df)

    def _plot_beneficiaries_evolution(self, df, ax):
        """Plot de l'évolution des bénéficiaires et demandes"""
        ax.plot(df['Annee'], df['Beneficiaires_Total'], label='Bénéficiaires Total', 
               linewidth=2, color=self.colors[0])
        ax.plot(df['Annee'], df['Demandes_Deposees'], label='Demandes Déposées', 
               linewidth=2, color=self.colors[1])
        ax.plot(df['Annee'], df['Decisions_Rendues'], label='Décisions Rendues', 
               linewidth=2, color=self.colors[2])
        
        ax.set_title('Évolution des Bénéficiaires et Demandes', fontsize=12, fontweight='bold')
        ax.set_xlabel('Année')
        ax.set_ylabel('Nombre')
        ax.legend()
        ax.grid(True, alpha=0.3)

    def _plot_disability_types(self, df, ax):
        """Plot de la répartition des types de handicap"""
        disability_columns = ['Handicap_Moteur', 'Handicap_Psychique', 'Handicap_Mental', 
                            'Handicap_Visuel', 'Handicap_Auditif', 'Polyhandicap', 
                            'Troubles_Cognitifs', 'Maladies_Rares']
        
        latest_data = df[disability_columns].iloc[-1]
        ax.pie(latest_data, labels=latest_data.index, autopct='%1.1f%%', 
               colors=self.colors[:len(disability_columns)])
        ax.set_title('Répartition des Types de Handicap (Dernière Année)', fontsize=12, fontweight='bold')

    def _plot_budget_structure(self, df, ax):
        """Plot de la structure du budget"""
        budget_columns = ['Subventions_Etat', 'Contribution_Departement', 
                         'Contribution_Collectivite', 'Autres_Financements']
        
        latest_budget = df[budget_columns].iloc[-1]
        ax.bar(latest_budget.index, latest_budget.values, color=self.colors[:len(budget_columns)])
        ax.set_title('Structure du Budget (Dernière Année)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Montant (M€)')
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

    def _plot_benefits_payments(self, df, ax):
        """Plot des prestations versées"""
        benefits_columns = ['AAH_Versees', 'PCH_Versees', 'ACE_Versees', 'MDA_Versees', 'AEEH_Versees']
        
        latest_benefits = df[benefits_columns].iloc[-1]
        ax.bar(latest_benefits.index, latest_benefits.values, color=self.colors[:len(benefits_columns)])
        ax.set_title('Prestations Versées (Dernière Année)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Montant (M€)')
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

    def _plot_performance_indicators(self, df, ax):
        """Plot des indicateurs de performance"""
        ax.plot(df['Annee'], df['Taux_Couverture'], label='Taux de Couverture', 
               linewidth=2, color=self.colors[0])
        ax.plot(df['Annee'], df['Taux_Insertion_Professionnelle'], label='Taux Insertion Pro', 
               linewidth=2, color=self.colors[1])
        ax.plot(df['Annee'], df['Taux_Scolarisation'], label='Taux Scolarisation', 
               linewidth=2, color=self.colors[2])
        
        ax.set_title('Indicateurs de Performance', fontsize=12, fontweight='bold')
        ax.set_xlabel('Année')
        ax.set_ylabel('Taux')
        ax.legend()
        ax.grid(True, alpha=0.3)

    def _plot_processing_quality(self, df, ax):
        """Plot des délais et satisfaction"""
        ax.plot(df['Annee'], df['Delai_Traitement_Moyen'], label='Délai Traitement (jours)', 
               linewidth=2, color=self.colors[0])
        ax.set_title('Délais de Traitement et Satisfaction', fontsize=12, fontweight='bold')
        ax.set_xlabel('Année')
        ax.set_ylabel('Délai (jours)', color=self.colors[0])
        ax.tick_params(axis='y', labelcolor=self.colors[0])
        ax.grid(True, alpha=0.3)
        
        ax2 = ax.twinx()
        ax2.plot(df['Annee'], df['Taux_Satisfaction'], label='Taux Satisfaction', 
                linewidth=2, color=self.colors[1])
        ax2.set_ylabel('Taux Satisfaction', color=self.colors[1])
        ax2.tick_params(axis='y', labelcolor=self.colors[1])
        
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

    def _plot_benefits_evolution(self, df, ax):
        """Plot de l'évolution des prestations"""
        benefits_columns = ['AAH_Versees', 'PCH_Versees', 'AEEH_Versees']
        
        for i, column in enumerate(benefits_columns):
            ax.plot(df['Annee'], df[column], label=column, 
                   linewidth=2, color=self.colors[i])
        
        ax.set_title('Évolution des Prestations Versées', fontsize=12, fontweight='bold')
        ax.set_xlabel('Année')
        ax.set_ylabel('Montant (M€)')
        ax.legend()
        ax.grid(True, alpha=0.3)

    def _plot_social_indicators(self, df, ax):
        """Plot des indicateurs sociaux"""
        # Taux de couverture
        ax.plot(df['Annee'], df['Taux_Couverture'], label='Taux de Couverture', 
               linewidth=2, color='#2A9D8F', alpha=0.8)
        
        ax.set_title('Indicateurs Sociaux et Éducatifs', fontsize=12, fontweight='bold')
        ax.set_ylabel('Taux de Couverture', color='#2A9D8F')
        ax.tick_params(axis='y', labelcolor='#2A9D8F')
        ax.grid(True, alpha=0.3)
        
        # Taux d'insertion professionnelle en second axe
        ax2 = ax.twinx()
        ax2.plot(df['Annee'], df['Taux_Insertion_Professionnelle'], label='Taux Insertion Pro', 
                linewidth=2, color='#E76F51', alpha=0.8)
        ax2.set_ylabel('Taux Insertion Professionnelle', color='#E76F51')
        ax2.tick_params(axis='y', labelcolor='#E76F51')
        
        # Taux de scolarisation en pointillés
        ax3 = ax.twinx()
        ax3.spines['right'].set_position(('outward', 60))
        ax3.plot(df['Annee'], df['Taux_Scolarisation'], label='Taux Scolarisation', 
                linewidth=2, color='#F9A602', alpha=0.8, linestyle='--')
        ax3.set_ylabel('Taux Scolarisation', color='#F9A602')
        ax3.tick_params(axis='y', labelcolor='#F9A602')
        
        # Combiner les légendes
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        lines3, labels3 = ax3.get_legend_handles_labels()
        ax.legend(lines1 + lines2 + lines3, labels1 + labels2 + labels3, loc='upper left')

    def _generate_mdph_insights(self, df):
        """Génère des insights analytiques pour la MDPH"""
        print(f"🏛️ INSIGHTS ANALYTIQUES - MDPH de {self.territoire} ({self.config['type']})")
        print("=" * 60)
        
        # 1. Statistiques de base
        print("\n1. 📈 STATISTIQUES GÉNÉRALES:")
        avg_beneficiaries = df['Beneficiaires_Total'].mean()
        avg_budget = df['Budget_Total'].mean()
        avg_requests = df['Demandes_Deposees'].mean()
        avg_decisions = df['Decisions_Rendues'].mean()
        
        print(f"Bénéficiaires moyens annuels: {avg_beneficiaries:.0f}")
        print(f"Budget moyen annuel: {avg_budget:.2f} M€")
        print(f"Demandes moyennes annuelles: {avg_requests:.0f}")
        print(f"Décisions moyennes annuelles: {avg_decisions:.0f}")
        
        # 2. Croissance
        print("\n2. 📊 TAUX DE CROISSANCE:")
        beneficiaries_growth = ((df['Beneficiaires_Total'].iloc[-1] / 
                               df['Beneficiaires_Total'].iloc[0]) - 1) * 100
        budget_growth = ((df['Budget_Total'].iloc[-1] / 
                         df['Budget_Total'].iloc[0]) - 1) * 100
        
        print(f"Croissance des bénéficiaires ({self.start_year}-{self.end_year}): {beneficiaries_growth:.1f}%")
        print(f"Croissance du budget ({self.start_year}-{self.end_year}): {budget_growth:.1f}%")
        
        # 3. Structure financière
        print("\n3. 📋 STRUCTURE FINANCIÈRE:")
        state_share = (df['Subventions_Etat'].mean() / df['Budget_Total'].mean()) * 100
        benefits_share = (df['Prestations_Versees'].mean() / df['Depenses_Total'].mean()) * 100
        
        print(f"Part des subventions de l'État: {state_share:.1f}%")
        print(f"Part des prestations dans les dépenses: {benefits_share:.1f}%")
        
        if self.config["type"] not in ["DROM"]:
            collectivity_share = (df['Contribution_Collectivite'].mean() / df['Budget_Total'].mean()) * 100
            print(f"Part de la collectivité: {collectivity_share:.1f}%")
        
        # 4. Performance opérationnelle
        print("\n4. 🎯 PERFORMANCE OPÉRATIONNELLE:")
        avg_processing_time = df['Delai_Traitement_Moyen'].mean()
        avg_satisfaction = df['Taux_Satisfaction'].mean() * 100
        avg_coverage = df['Taux_Couverture'].mean() * 100
        avg_employment = df['Taux_Insertion_Professionnelle'].mean() * 100
        
        print(f"Délai de traitement moyen: {avg_processing_time:.0f} jours")
        print(f"Taux de satisfaction moyen: {avg_satisfaction:.1f}%")
        print(f"Taux de couverture moyen: {avg_coverage:.1f}%")
        print(f"Taux d'insertion professionnelle moyen: {avg_employment:.1f}%")
        
        # 5. Spécificités territoriales
        print(f"\n5. 🌟 SPÉCIFICITÉS DE {self.territoire.upper()} ({self.config['type']}):")
        print(f"Population couverte: {self.config['population_base']:,}")
        print(f"Spécificités: {', '.join(self.config['specificites'])}")
        
        # 6. Événements marquants
        print("\n6. 📅 ÉVÉNEMENTS MARQUANTS MDPH OUTRE-MER:")
        print("• 2005: Création des MDPH par la loi handicap")
        print("• 2006-2010: Mise en place progressive dans les Outre-Mer")
        print("• 2011-2015: Développement de la PCH et adaptation aux spécificités locales")
        print("• 2017: Ouragan Irma (impact important à Saint-Martin)")
        print("• 2020-2021: Adaptation aux contraintes COVID-19 (isolement renforcé)")
        print("• 2023-2025: Stratégie nationale handicap renforcée pour les Outre-Mer")
        
        # 7. Recommandations adaptées aux spécificités
        print("\n7. 💡 RECOMMANDATIONS STRATÉGIQUES:")
        
        if "zones_reculees" in self.config["specificites"] or "isolement" in self.config["specificites"]:
            print("• Déployer massivement la télé-expertise et les consultations à distance")
            print("• Développer des équipes mobiles pluridisciplinaires")
            print("• Renforcer les moyens de transport adapté")
            
        if "jeunesse_population" in self.config["specificites"]:
            print("• Développer l'accompagnement scolaire et professionnel des jeunes")
            print("• Renforcer les dispositifs d'orientation précoce")
            print("• Créer des partenariats avec les établissements scolaires")
            
        if "precarite" in self.config["specificites"]:
            print("• Simplifier les démarches administratives")
            print("• Renforcer l'accompagnement social des bénéficiaires")
            print("• Développer les partenariats avec les acteurs sociaux")
            
        if "traditions_culturelles" in self.config["specificites"]:
            print("• Adapter les pratiques aux spécificités culturelles")
            print("• Former les professionnels à l'interculturalité")
            print("• Impliquer les représentants des communautés")
            
        if "touristique" in self.config["specificites"]:
            print("• Développer l'accessibilité des infrastructures touristiques")
            print("• Former les professionnels du tourisme à l'accueil des personnes handicapées")
            
        print("• Améliorer l'accessibilité numérique des services")
        print("• Renforcer la formation des professionnels aux spécificités locales")
        print("• Développer les échanges de bonnes pratiques entre MDPH d'Outre-Mer")

def main():
    """Fonction principale pour les MDPH des DROM-COM"""
    # Liste complète des territoires d'outre-mer
    territoires = [
        # DROM
        "Guadeloupe", "Martinique", "Guyane", "La Réunion", "Mayotte",
        # COM
        "Saint-Martin", "Saint-Barthélemy", "Saint-Pierre-et-Miquelon", "Wallis-et-Futuna",
        # POM
        "Polynésie française", "Nouvelle-Calédonie",
        # TAAF
        "Terres australes et antarctiques françaises"
    ]
    
    print("🏛️ ANALYSE DES MDPH DES OUTRE-MER FRANÇAIS (2005-2025)")
    print("=" * 60)
    print("DROM • COM • POM • TAAF")
    print("=" * 60)
    
    # Demander à l'utilisateur de choisir un territoire
    print("Liste des territoires disponibles:")
    for i, territoire in enumerate(territoires, 1):
        print(f"{i}. {territoire}")
    
    try:
        choix = int(input("\nChoisissez le numéro du territoire à analyser: "))
        if choix < 1 or choix > len(territoires):
            raise ValueError
        territoire_selectionne = territoires[choix-1]
    except (ValueError, IndexError):
        print("Choix invalide. Sélection de La Réunion par défaut.")
        territoire_selectionne = "La Réunion"
    
    # Initialiser l'analyseur
    analyzer = MDPHDROMCOMAnalyzer(territoire_selectionne)
    
    # Générer les données
    mdph_data = analyzer.generate_mdph_data()
    
    # Sauvegarder les données
    output_file = f'MDPH_{territoire_selectionne}_data_2005_2025.csv'
    mdph_data.to_csv(output_file, index=False)
    print(f"💾 Données sauvegardées: {output_file}")
    
    # Aperçu des données
    print("\n👀 Aperçu des données:")
    print(mdph_data[['Annee', 'Beneficiaires_Total', 'Budget_Total', 'Demandes_Deposees', 'Taux_Couverture']].head())
    
    # Créer l'analyse
    print("\n📈 Création de l'analyse MDPH...")
    analyzer.create_mdph_analysis(mdph_data)
    
    print(f"\n✅ Analyse de la MDPH de {territoire_selectionne} terminée!")
    print(f"📊 Période: {analyzer.start_year}-{analyzer.end_year}")
    print(f"🏷️ Type: {analyzer.config['type']}")
    print("📦 Données: Bénéficiaires, budget, prestations, performance, indicateurs sociaux")

if __name__ == "__main__":
    main()