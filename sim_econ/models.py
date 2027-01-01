"""Modelli dati principali per la simulazione economica agent-based."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, List, Optional
import numpy as np


class ItemType(str, Enum):
    """Distinzione ontologica tra beni fisici accumulabili e servizi immateriali."""

    GOOD = "good"        # Materiale: accumulabile, rivendibile, durata shelf_life_days (1,2,3.. o inf)
    SERVICE = "service"  # Immateriale: capacita massima giornaliera, non accumulabile ne rivendibile


class AgentStrategy(str, Enum):
    """Archetipi comportamentali degli agenti."""

    PRODUCER = "producer"          # Produce e scambia a prezzi equi / costi marginali
    HOARDER = "hoarder"            # Accaparratore: accumula beni per speculare in scarsita
    INTERMEDIARY = "intermediary"  # Parassita / intermediario: produce poco o nulla, arbitraggi


@dataclass
class ItemSpec:
    """Specifica parametrica di un bene materiale o servizio immateriale."""

    item_id: int
    name: str
    item_type: ItemType
    shelf_life_days: float = math.inf  # Per beni: durata in giorni (1, 2, 3, 4, 100... oppure inf = non deperibile)
    durability: float = 1.0            # Fattore moltiplicativo residuo opzionale (1.0 = nessun decadimento frazionario extra)
    base_value: float = 1.0            # Valore di riferimento iniziale (usato come scala relativa nel baratto)
    essential: bool = True             # Se True, contribuisce al rischio sistemico di collasso
    reconversion_difficulty: float = 1.0  # Fattore moltiplicativo per il tempo di riconversione verso questo item

    def effective_durability(self) -> float:
        """Restituisce un indice [0, 1] di tenuta nel tempo per valutare l'uso come riserva di valore."""
        if self.item_type == ItemType.SERVICE:
            return 0.0
        base_dur = float(np.clip(self.durability, 0.0, 1.0))
        if not math.isfinite(self.shelf_life_days):
            return base_dur
        if self.shelf_life_days <= 0.0:
            return 0.0
        # 1g->0.33, 2g->0.50, 3g->0.60, 10g->0.83, 100g->0.98, inf->1.00
        shelf_factor = self.shelf_life_days / (self.shelf_life_days + 2.0)
        return float(base_dur * shelf_factor)


@dataclass
class AgentSpec:
    """Specifica iniziale parametrica di un singolo agente."""

    agent_id: int
    name: str
    produced_item: Optional[int]     # ID bene/servizio prodotto (None per puro parassita/intermediario)
    production_qty: float            # Quantita (o capacita giornaliera di servizio) prodotta per ciclo
    production_interval_hours: int = 24  # Ogni quante ore produce (default 1 volta/giorno)
    production_hour: int = 0         # Ora del ciclo in cui avviene la produzione
    strategy: AgentStrategy = AgentStrategy.PRODUCER
    initial_inventory: Dict[int, float] = field(default_factory=dict)
    # Requisiti di consumo: item_id -> quantita richiesta per periodo
    consumption_qty: Dict[int, float] = field(default_factory=dict)
    # Periodo di consumo in ore: item_id -> ore (default 24h = giornaliero, 720h = mensile, ecc.)
    consumption_period_hours: Dict[int, int] = field(default_factory=dict)
    # Tempo massimo di privazione z_{i,k} in ore prima della morte (np.inf = non letale)
    max_deprivation_hours: Dict[int, float] = field(default_factory=dict)
    # Parametri comportamentali individuali (evolutivi se learning abilitato)
    hoarding_target_days: float = 0.0
    markup_aggression: float = 0.0
    reconversion_sensitivity: float = 1.0
    rebellion_propensity: float = 0.35  # Propensione individuale alla ribellione [0..1]


@dataclass
class AgentState:
    """Stato dinamico runtime di un agente durante la simulazione."""

    spec: AgentSpec
    alive: bool = True
    death_step: Optional[int] = None
    death_cause_item: Optional[int] = None

    # Inventario corrente: item_id -> quantita totale posseduta (o capacita residua giornaliera per i servizi)
    inventory: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    # Lotti FIFO per tenere traccia dell'eta in giorni dei beni deperibili: item_id -> [[qty, age_days], ...]
    item_batches: Dict[int, List[List[float]]] = field(default_factory=dict)
    # Quanto gia consumato nel periodo corrente per ciascun item
    consumed_in_period: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    # Ore di privazione cumulate Δt_{i,k} da quando il requisito non e stato soddisfatto
    deprivation_hours: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    # Livello offerta / valore soggettivo corrente y_{i,k}(t)
    bid_values: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    # Prezzo minimo richiesto ask_value[i, k]
    ask_values: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    # Tasso di rialzo corrente x_{i,k}(t)
    urgency_rates: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    # Livello di desiderio normalizzato/composito per item
    desire_levels: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))

    # Produzione corrente (puo cambiare per riconversione produttiva)
    current_produced_item: Optional[int] = None
    current_production_qty: float = 0.0
    production_shock_factor: float = 1.0
    reconversion_target: Optional[int] = None
    reconversion_remaining_hours: int = 0

    # Contatori economici
    total_produced: float = 0.0
    total_trades_count: int = 0
    total_trade_volume: float = 0.0
    cumulative_utility: float = 0.0
    stress_level: float = 0.0
    rebellion_cooldown: int = 0

    def add_stock(self, item_id: int, qty: float, age_days: float = 0.0) -> None:
        """Aggiunge quantita di un item registrando il lotto FIFO con la sua eta."""
        if qty <= 1e-12:
            return
        self.inventory[item_id] += qty
        batches = self.item_batches.setdefault(item_id, [])
        for b in batches:
            if abs(b[1] - age_days) < 1e-9:
                b[0] += qty
                return
        batches.append([float(qty), float(age_days)])
        batches.sort(key=lambda b: b[1], reverse=True)  # Piu vecchi in testa per consumo FIFO

    def consume_fifo(self, item_id: int, qty: float) -> float:
        """Consuma/rimuove quantita partendo dai lotti piu vecchi (FIFO)."""
        if qty <= 1e-12 or self.inventory[item_id] <= 1e-12:
            return 0.0
        taken = min(float(self.inventory[item_id]), float(qty))
        self.inventory[item_id] = max(0.0, self.inventory[item_id] - taken)
        batches = self.item_batches.get(item_id)
        if not batches:
            return taken
        rem = taken
        kept: List[List[float]] = []
        for b_qty, b_age in batches:
            if rem <= 1e-12:
                kept.append([b_qty, b_age])
            elif b_qty <= rem + 1e-12:
                rem = max(0.0, rem - b_qty)
            else:
                kept.append([b_qty - rem, b_age])
                rem = 0.0
        self.item_batches[item_id] = kept
        if not kept:
            self.inventory[item_id] = 0.0
        return taken

    def transfer_fifo_to(self, other: "AgentState", item_id: int, qty: float) -> float:
        """Trasferisce lotti FIFO preservandone l'eta residua verso l'acquirente."""
        if qty <= 1e-12 or self.inventory[item_id] <= 1e-12:
            return 0.0
        taken = min(float(self.inventory[item_id]), float(qty))
        self.inventory[item_id] = max(0.0, self.inventory[item_id] - taken)
        batches = self.item_batches.get(item_id)
        if not batches:
            other.add_stock(item_id, taken, 0.0)
            return taken

        rem = taken
        kept: List[List[float]] = []
        for b_qty, b_age in batches:
            if rem <= 1e-12:
                kept.append([b_qty, b_age])
            elif b_qty <= rem + 1e-12:
                other.add_stock(item_id, b_qty, b_age)
                rem = max(0.0, rem - b_qty)
            else:
                other.add_stock(item_id, rem, b_age)
                kept.append([b_qty - rem, b_age])
                rem = 0.0
        self.item_batches[item_id] = kept
        if not kept:
            self.inventory[item_id] = 0.0
        return taken

    def age_and_expire_goods(self, item_id: int, shelf_life_days: float, durability: float) -> float:
        """Invecchia i lotti di 1 giorno a mezzanotte ed elimina quelli oltre shelf_life_days."""
        if self.inventory[item_id] <= 1e-12:
            self.inventory[item_id] = 0.0
            self.item_batches[item_id] = []
            return 0.0

        batches = self.item_batches.get(item_id, [[float(self.inventory[item_id]), 0.0]])
        expired_qty = 0.0
        surviving: List[List[float]] = []
        dur = float(np.clip(durability, 0.0, 1.0))

        for b_qty, b_age in batches:
            new_age = b_age + 1.0
            if math.isfinite(shelf_life_days) and new_age >= shelf_life_days - 1e-9:
                expired_qty += b_qty
            else:
                new_qty = b_qty * dur
                if new_qty > 1e-9:
                    surviving.append([new_qty, new_age])

        self.item_batches[item_id] = surviving
        self.inventory[item_id] = float(sum(b[0] for b in surviving))
        return expired_qty


@dataclass
class TradeRecord:
    """Registrazione di uno scambio bilaterale (baratto diretto o via moneta-merce)."""

    step: int
    day: int
    hour: int
    buyer_id: int
    seller_id: int
    item_bought: int
    qty_bought: float
    item_paid: int
    qty_paid: float
    exchange_ratio: float  # qty_paid / qty_bought
    buyer_crisis: bool
    gouging_ratio: float
    is_indirect_resale: bool
    seller_satiated_on_payment: bool = False


@dataclass
class ReconversionEvent:
    """Evento di riconversione produttiva di un agente."""

    step: int
    agent_id: int
    old_item: Optional[int]
    new_item: int


@dataclass
class DeathEvent:
    """Evento di morte di un agente per privazione."""

    step: int
    day: int
    hour: int
    agent_id: int
    cause_item: int
    deprivation_hours: float


@dataclass
class RebellionEvent:
    """Evento di ribellione ed espropriazione di beni da un agente piu ricco."""

    step: int
    day: int
    hour: int
    rebel_id: int
    target_id: int
    seized_units: float
    stress: float


@dataclass
class SimulationHistory:
    """Serie temporali complete della simulazione per analisi, plotting ed export."""

    steps: np.ndarray                         # (T,)
    days: np.ndarray                          # (T,)
    hours: np.ndarray                         # (T,)
    item_names: List[str]
    item_types: List[str]
    agent_names: List[str]

    # Tensori (T, N_agents, N_items)
    available_inventory: np.ndarray           # Beni disponibili / capacita servizio in mano a ciascun agente
    accumulated_surplus: np.ndarray           # Surplus accumulato oltre il fabbisogno del periodo
    desire_level: np.ndarray                  # Livello di "desiderio" per ciascun agente e item
    bid_values: np.ndarray                    # Valutazione offerta y_{i,k}(t)
    urgency_rate: np.ndarray                  # Tasso di rialzo x_{i,k}(t)
    deprivation_hours: np.ndarray             # Ore di privazione Δt_{i,k}(t)

    # Serie aggregate (T, N_items)
    total_available_by_item: np.ndarray       # Totale disponibile nel sistema per item
    total_accumulated_by_item: np.ndarray     # Totale surplus accumulato per item
    mean_desire_by_item: np.ndarray           # Desiderio medio tra agenti vivi per item
    max_desire_by_item: np.ndarray            # Picco di desiderio (panico) per item
    mean_price_index_by_item: np.ndarray      # Indice prezzo/valore medio scambiato o offerto
    commodity_money_score: np.ndarray         # Punteggio di emergenza spontanea come moneta-merce
    active_producers_by_item: np.ndarray      # Numero di produttori vivi per item

    # Serie per agente (T, N_agents)
    alive_mask: np.ndarray                    # bool (T, N_agents)
    agent_wealth_value: np.ndarray            # Ricchezza stimata ai prezzi correnti (T, N_agents)
    agent_strategy_code: np.ndarray           # 0=producer, 1=hoarder, 2=intermediary
    agent_produced_item: np.ndarray           # ID item prodotto (-1 se nessuno)

    # Serie globali (T,)
    alive_count: np.ndarray
    trades_per_step: np.ndarray
    gini_wealth: np.ndarray

    # Eventi discreti e grafo finale
    trades: List[TradeRecord] = field(default_factory=list)
    deaths: List[DeathEvent] = field(default_factory=list)
    reconversions: List[ReconversionEvent] = field(default_factory=list)
    rebellions: List[RebellionEvent] = field(default_factory=list)
    total_aid_gifts: int = 0
    total_redistributed_units: float = 0.0
    total_rebellions: int = 0
    total_expropriated_units: float = 0.0
    mean_stress: Optional[np.ndarray] = None
    rebellions_per_step: Optional[np.ndarray] = None
    final_adjacency: Optional[np.ndarray] = None
    final_trust: Optional[np.ndarray] = None
