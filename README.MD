📊 Quantitative Sports Betting System (Q-SBS)
🎯 Overview

Este sistema es un motor cuantitativo de apuestas deportivas completamente determinístico, diseñado para operar como un trading desk automatizado.

Su objetivo no es predecir resultados con IA, sino:

Detectar ineficiencias del mercado mediante modelos estadísticos y convertirlas en decisiones de trading con control de riesgo.

🧠 Core Philosophy

El sistema opera bajo estos principios:

No hay predicción basada en LLMs
Solo modelos matemáticos:
Poisson (goles esperados)
Elo Rating (fuerza relativa)
Toda decisión debe tener:
Probabilidad modelada
Probabilidad de mercado
Expected Value (EV)
Confianza (confidence score)
Ningún partido es descartado sin evaluación probabilística (salvo exclusión explícita de ligas)
⚙️ System Architecture

1. Data Layer
   API-Football (stats, fixtures, históricos)
   The Odds API (cuotas en tiempo real)

Features:

Entity Resolution (fuzzy matching de equipos y ligas)
League normalization
Cross-source validation 2. Market Layer

Market Intersection Engine

Responsable de:

Filtrar ligas Tier-1
Validar existencia en ambas APIs
Prevenir ruido de ligas irrelevantes

Tier-1 leagues:

Premier League
La Liga
Serie A
Ligue 1
Brasileirão
Liga Profesional Argentina
Copa Libertadores
Copa Sudamericana
UEFA Champions League 3. Statistical Engine
Poisson Model
Estima goles esperados (λ home / away)
Basado en forma reciente + media liga
Elo System
Rating dinámico por equipo
Ajuste de fuerza relativa
Hybrid Probability Output
P(home), P(draw), P(away) 4. Market Analysis Layer
Conversión de odds → implied probability
Detection of inefficiencies
Edge calculation:
Edge = Model Probability - Market Probability 5. EV Engine
EV = (probability × odds) - 1

Reglas:

EV > 0 → candidato a apuesta
EV ≤ 0 → descartado 6. Confidence Engine (CRÍTICO)

Cada apuesta tiene un score de confianza:

Factores:

data quality (sample size)
model stability
league strength
market efficiency

Output:

confidence ∈ [0.0 – 1.0] 7. Risk Engine (Kelly Fractional)

Stake calculation:

stake = kelly_fraction × confidence_adjusted_edge

Reglas:

Máximo riesgo por bet: 5% bankroll
Ajuste por volatilidad
Reducción automática en baja confianza 8. Decision Layer (OUTPUT FINAL)

El sistema SIEMPRE produce una de estas salidas:

🔹 BET RECOMMENDATION

Incluye:

Partido
Mercado (1X2 / goals / corners / props si aplica)
Probabilidades modelo
Cuota mercado
Edge
EV
Confidence
Stake recomendado
Justificación cuantitativa
🔹 SKIPPED MATCH

Solo si:

EV ≤ 0
o exclusión explícita por liga
📈 Paper Trading System
SQLite-based ledger
Registra todas las apuestas simuladas
Settlement automático post-match
Tracking de:
ROI
Win rate
Drawdown
Sharpe ratio
CLV (Closing Line Value)
📊 Daily Report Output

Genera:

/bets/betsDD-MM.md

Incluye:

1. Top Bets
   ordenadas por EV × confidence
2. Secondary Bets
   edge positivo pero baja confianza
3. Skipped Matches
   con razones explícitas
4. Performance Metrics
   ROI total
   CLV promedio
   Sharpe ratio
   Drawdown
   Win rate
   🔍 System Behavior Rules
   MUST
   Evaluar TODOS los partidos Tier-1 disponibles
   Generar decisión incluso con baja data (usando priors)
   Mantener trazabilidad completa del pipeline
   Priorizar EV + confidence, no solo EV
   MUST NOT
   No usar LLMs para predicción
   No eliminar partidos sin evaluación
   No detener pipeline por sample_size = 0
   No generar apuestas sin cálculo probabilístico
   📉 Expected System Behavior (REAL WORLD)

Por día típico:

5–20 partidos Tier-1 evaluados
1–5 apuestas generadas
30–70% descartados por EV negativo
0% bloqueo total del pipeline
🧪 Validation Criteria

El sistema es considerado operativo si:

Genera apuestas diarias reales
Mantiene ROI positivo o controlado
No se queda en estado de “0 bets”
Produce decisiones interpretables
🚀 Final Goal

Este sistema debe comportarse como:

Un hedge fund cuantitativo automatizado aplicado a mercados deportivos

⚠️ Known Failure Modes
Data starvation (sample size issues)
Over-filtering en Market Layer
EV gating demasiado agresivo
Falta de fallback priors
🧠 Summary

Este sistema no busca certeza.

Busca:

ventaja estadística repetible con control de riesgo
