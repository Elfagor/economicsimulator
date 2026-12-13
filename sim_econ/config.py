"""Configurazione parametrica completa del simulatore economico."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from .models import AgentSpec, AgentStrategy, ItemSpec, ItemType


@dataclass
class SimulationConfig:
    """Tutti i parametri del modello, dal caso 1-1-1-1 stazionario ai casi complessi."""

    name: str = "simulazione"
    seed: int = 42

    # --- Tempo ---
    num_days: int = 30
    hours_per_day: int = 24
    production_schedule: str = "start_of_day"  # "start_of_day", "hourly_distributed", "at_agent_hour"
    consumption_mode: str = "continuous_and_eod"  # "eod_only" (entro le 24) | "continuous_and_eod"
    record_agent_item_tensors: bool = True     # False risparmia RAM su sweep batch molto grandi (es. N=1000)

    # --- Ontologia Beni vs Servizi ---
    resell_goods_by_anyone: bool = True       # True: beni rivendibili da chiunque; False: solo produttori ("prima battuta")
    services_producer_only: bool = True       # True: servizi vendibili solo dal produttore originario
    services_expire_eod: bool = True          # True: servizi deperiscono a fine giornata (mezzanotte)
    apply_good_durability_eod: bool = True    # Applica decadimento (1 - durability) ai beni a fine giornata

    # --- Quantita e Baratto ---
    allow_fractional_quantities: bool = False  # False: scambi discreti interi (es. 123 A per 72 B); True: continui
    max_trades_per_agent_per_hour: int = 8
    enable_service_eod_discount: bool = True   # True: chi produce servizi abbassa il prezzo vicino a mezzanotte
    service_eod_discount_power: float = 1.5    # Quanto crolla il potere contrattuale di chi produce servizi a fine giornata
    service_eod_floor_ratio: float = 0.08      # Valore minimo accettato dal produttore di servizi a fine giornata
    enable_bid_escalation: bool = True         # True: se non trova il bene, l'agente alza l'offerta y(1+x)
    bid_escalation_essentials_only: bool = False  # True: aumenta le offerte solo per beni/servizi essenziali
    enable_bid_relaxation: bool = True         # True: quando sazio, l'offerta/desiderio si rilassa (demotivazione) verso baseline
    enable_ask_price_adaptation: bool = True   # True: i venditori aggiornano ask_values ai prezzi di mercato
    price_relaxation_rate: float = 0.15        # Rilassamento offerta verso baseline quando il bisogno e soddisfatto
    max_bid_multiplier: float = 500.0          # Limite superiore di sicurezza per esplosioni iperboliche
    enable_deprivation_death: bool = True      # True: dopo z ore di privazione l'agente muore ed esce dalla simulazione

    # --- Urgenza Biologica: x_{i,k}(t) = x_0 * (1 / (z_{i,k} - Δt_{i,k}))^alpha ---
    urgency_mode: str = "hyperbolic"           # "constant" | "hyperbolic"
    base_bid_increment_x0: float = 0.05        # x_0
    urgency_alpha: float = 1.2                 # esponente alpha
    urgency_epsilon: float = 0.5               # soglia minima (z - Δt) per evitare divisione per zero
    urgency_normalize_by_z: bool = True        # True: x(t=0)=x0 e esplode come (z/(z-Δt))^alpha; False: formula pura x0/(z-Δt)^alpha

    # --- Predazione da Scarsita, Accaparramento & Arbitraggio ---
    enable_scarcity_predation: bool = True
    hoarder_withhold_in_peace: bool = True     # Accaparratore trattiene beni essenziali finche i compratori non sono in crisi (a meno di forte premio)
    enable_hoarding_purchases: bool = True     # True: accaparratori/intermediari comprano beni extra oltre il fabbisogno
    enable_intermediary_arbitrage: bool = True # True: intermediari sfruttano spread locali tra vicini per arbitraggio
    predation_markup_factor: float = 1.5       # Rialzo extra applicato da hoarder/intermediari verso compratori in crisi
    crisis_remaining_ratio: float = 0.35       # Sotto questa frazione di z residuo, il compratore e considerato in crisi

    # --- Aiuto Reciproco (Altruismo), Ridistribuzione & Ribellione ---
    enable_altruism: bool = False              # True: gli agenti con surplus aiutano i vicini in crisi (cessione gratuita)
    altruism_gift_fraction: float = 0.25       # Quota massima di surplus destinabile ad aiuto in crisi
    enable_wealth_redistribution: bool = False # True: prelievo progressivo sul surplus di beni accumulati e ridistribuzione ai piu poveri
    redistribution_rate: float = 0.15          # Quota prelevata dal surplus eccedente la media
    redistribution_interval_days: int = 1      # Ogni quanti giorni avviene la ridistribuzione
    enable_rebellion: bool = False             # True: agenti stressati da bisogno e disparita si ribellano ed espropriano surplus ai ricchi
    rebellion_stress_threshold: float = 0.55   # Soglia di stress effettivo (propensione * stress) per ribellarsi
    rebellion_seize_fraction: float = 0.40     # Quota di surplus espropriabile al bersaglio in caso di ribellione
    rebellion_inequality_weight: float = 0.45  # Peso della disparita di ricchezza vs bisogno biologico nello stress
    rebellion_cooldown_hours: int = 12         # Ore di pausa tra due ribellioni dello stesso agente

    # --- Moneta-Merce Endogena ---
    enable_commodity_money: bool = True
    commodity_money_sensitivity: float = 0.85  # Peso del valore monetario percepito nell'accettare beni non necessari subito
    commodity_money_ema_alpha: float = 0.25    # Velocita aggiornamento stima domanda/liquidita dei beni

    # --- Rete Sociale, Informazione e Reputazione (Niente Mercato Centrale) ---
    central_market: bool = False               # False: rete locale; True: mercato centrale (tutti vedono tutti)
    network_topology: str = "watts_strogatz"   # "complete" | "erdos_renyi" | "watts_strogatz" | "barabasi_albert" | "ring"
    network_param_k: int = 4                   # Grado medio / k vicini per Watts-Strogatz o m per Barabasi
    network_param_p: float = 0.25              # Probabilita connessione (ER) o rewiring (WS)
    neighbors_contacted_per_hour: int = 3      # Quanti vicini contatta ogni ora ciascun agente
    enable_referrals: bool = True              # "Chi ha questo bene?" propagazione informazione su rete
    referral_max_links_per_query: int = 2
    enable_reputation: bool = True             # Memoria relazionale e boicottaggio
    gouging_threshold_ratio: float = 1.8       # Oltre questo sovrapprezzo in crisi scatta la penalita reputazionale
    reputation_penalty: float = 0.35
    reputation_recovery_per_day: float = 0.03
    boycott_trust_threshold: float = 0.35      # In tempo di pace boicotta venditori con fiducia sotto soglia

    # --- Collasso a Cascata & Riconversione Produttiva ---
    enable_reconversion: bool = True
    reconversion_price_trigger: float = 2.2    # Rapporto valore atteso nuovo/vecchio bene oltre cui riconvertire
    reconversion_base_hours: int = 48          # Ore necessarie a imparare il nuovo mestiere (scalate da difficulty)
    reconversion_allow_services: bool = True
    reconversion_on_dying_producer: bool = True  # Riconversione anticipata se un produttore vicino sta morendo

    # --- Apprendimento / Strategia Evolutiva ---
    enable_learning: bool = True
    learning_mode: str = "evolutionary"        # "evolutionary" (imitazione+crossover+mutazione) | "rl" (Q-learning/bandit su ricompensa)
    learning_interval_days: int = 3
    learning_imitation_prob: float = 0.35      # Probabilita di imitare il vicino piu ricco/sopravvissuto
    learning_mutation_std: float = 0.12

    # --- Specifiche Item & Agenti ---
    items: List[ItemSpec] = field(default_factory=list)
    agents: List[AgentSpec] = field(default_factory=list)

    @property
    def total_steps(self) -> int:
        return self.num_days * self.hours_per_day

    @staticmethod
    def _parse_optional_inf(val: Any, default: float = math.inf) -> float:
        if val is None:
            return default
        if isinstance(val, str) and val.strip().lower() in ("inf", "infinity", "infinito", ""):
            return math.inf
        return float(val)

    def to_dict(self) -> Dict[str, Any]:
        """Converte la configurazione in dizionario serializzabile JSON."""
        data = asdict(self)
        for it in data["items"]:
            it["item_type"] = it["item_type"].value if isinstance(it["item_type"], ItemType) else str(it["item_type"])
            sl = it.get("shelf_life_days", math.inf)
            it["shelf_life_days"] = None if (sl is None or not math.isfinite(float(sl))) else float(sl)
        for ag in data["agents"]:
            ag["strategy"] = ag["strategy"].value if isinstance(ag["strategy"], AgentStrategy) else str(ag["strategy"])
            ag["max_deprivation_hours"] = {
                str(k): (None if (v is None or not math.isfinite(float(v))) else float(v))
                for k, v in ag.get("max_deprivation_hours", {}).items()
            }
        return data

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SimulationConfig":
        raw = dict(data)
        items = [
            ItemSpec(
                item_id=int(it["item_id"]),
                name=str(it["name"]),
                item_type=ItemType(it["item_type"]),
                shelf_life_days=cls._parse_optional_inf(it.get("shelf_life_days", math.inf), math.inf),
                durability=float(it.get("durability", 1.0)),
                base_value=float(it.get("base_value", 1.0)),
                essential=bool(it.get("essential", True)),
                reconversion_difficulty=float(it.get("reconversion_difficulty", 1.0)),
            )
            for it in raw.get("items", [])
        ]
        agents = []
        for ag in raw.get("agents", []):
            agents.append(
                AgentSpec(
                    agent_id=int(ag["agent_id"]),
                    name=str(ag["name"]),
                    produced_item=int(ag["produced_item"]) if ag.get("produced_item") is not None else None,
                    production_qty=float(ag.get("production_qty", 0.0)),
                    production_interval_hours=int(ag.get("production_interval_hours", 24)),
                    production_hour=int(ag.get("production_hour", 0)),
                    strategy=AgentStrategy(ag.get("strategy", "producer")),
                    initial_inventory={int(k): float(v) for k, v in ag.get("initial_inventory", {}).items()},
                    consumption_qty={int(k): float(v) for k, v in ag.get("consumption_qty", {}).items()},
                    consumption_period_hours={int(k): int(v) for k, v in ag.get("consumption_period_hours", {}).items()},
                    max_deprivation_hours={
                        int(k): cls._parse_optional_inf(v, math.inf)
                        for k, v in ag.get("max_deprivation_hours", {}).items()
                    },
                    hoarding_target_days=float(ag.get("hoarding_target_days", 0.0)),
                    markup_aggression=float(ag.get("markup_aggression", 0.0)),
                    reconversion_sensitivity=float(ag.get("reconversion_sensitivity", 1.0)),
                    rebellion_propensity=float(ag.get("rebellion_propensity", 0.35)),
                )
            )
        raw["items"] = items
        raw["agents"] = agents
        return cls(**raw)

    @classmethod
    def load_json(cls, path: str | Path) -> "SimulationConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
