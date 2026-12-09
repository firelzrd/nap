# Nap (Neural Adaptive Predictor) CPUIdle Governor

A Linux cpuidle governor for x86-64. Every time a CPU goes idle, Nap picks
the idle state that costs the least **energy plus the wakeup delay a user's
program would wait for**. The power profile sets how much a µs of waiting is
worth. Nap needs no setup: it starts from the idle driver's own figures and
learns on the running machine.

<div align="center"><img width="416" height="369" alt="nap" src="https://github.com/user-attachments/assets/a2861a8d-15cf-4b0e-9c09-6c86001ebbb7" /></div>

**v0.7.0** (2026-12-10) for Linux 6.12.

## At a glance

![Nap against teo](doc/perf.svg)

*Out of the box (no calibration), against `teo` on three machines. Top: the
mean delay of a timer wakeup (`cyclictest`), alone and under a bursty load.
Bottom: package power against `teo`.*

| | mean wakeup delay vs `teo` | power vs `teo` |
|---|---|---|
| `balanced` | 1.6–2.6× shorter (Zen 5 bursty: 13 % longer) | −10 % to +3 % |
| `performance` | 1.0–5.2× shorter | 0 % to +7 % (Comet Lake-Y: timer +31 %, idle +58 %) |

## Install

Apply the patch to Linux 6.12.74, enable `CONFIG_CPU_IDLE_GOV_NAP=y` (GCC 12
or later, or clang), and boot with `cpuidle.governor=nap`:

```sh
cd /path/to/linux
patch -p1 < /path/to/nap/patches/stable/0001-6.12.74-nap-v0.7.0.patch
```

To switch at run time instead:

```sh
echo nap | sudo tee /sys/devices/system/cpu/cpuidle/current_governor
```

## How it works

**The choice.** A deep idle state saves more power but takes longer to wake
from, and going in and out costs energy. It pays only if the CPU stays idle
long enough, and nobody knows how long that will be.

![Light or deep sleep](doc/intro-depth.svg)

**What ends an idle.** The CPU's own timer is known in advance. A device
interrupt, or another CPU waking a task here, is a surprise. Nap predicts
only the surprises: for each source, how likely the next one is at each
moment, from how long ago the last one came.

![What ends a sleep](doc/intro-wakeups.svg)

**Which delays count.** A slow wakeup matters only when a user's program is
waiting for it: a keystroke, a network reply, a frame. Nap learns, for each
kind of wakeup, how often a user task runs right after it, and counts the
delay only in that share.

![The delay counts only when a user's program waits](doc/intro-user.svg)

**Plans.** Nap chooses among a few plans: a state; a shallow state that goes
deeper after a while (*promotion*); a deep state woken at a fixed interval so
its exit stays short (*refresh*). For each plan a table holds the energy and
the delay if the idle ends at a given time. Nap weighs the table by the
prediction and takes the cheapest plan.

![From the prediction to the choice](doc/intro-choice.svg)

**Known timers.** Before the CPU's own timer, Nap can leave a deep state a
little early and poll for the rest, so the program finds the CPU awake
(*prewake*). It does so only when polling is cheaper than the wait.

**Tables.** Without a calibration Nap builds the tables at boot from the
driver's exit latencies and target residencies, then learns the real exit
delays as it runs. A calibration of the machine (power and wakeup times
measured, loaded through sysfs) makes them more precise.

## Power profiles

`power_profile` sets the weight of a µs of waiting against the driver's own
scale of energy, so a profile means the same on a phone and on a server.

| profile | weight | used by `auto` |
|---|---|---|
| `performance` | 57 | on mains power, or with no power-supply device (desktops) |
| `balanced` | 3 | |
| `powersave` | 2.1 | on battery |

![Which plan wins](doc/decision.svg)

*The best plan as surprises come more or less often. A higher weight keeps
the CPU shallow longer, and polls for the most frequent surprises.*

## Measured performance

Three machines, each on its own kernel, Nap loaded as a module and switched
at run time against `teo`:

- AMD Ryzen AI Max+ 395 (Zen 5, 16 cores / 32 threads), `acpi_idle`;
- Intel Core i5-10210Y (Comet Lake-Y, 4 cores / 8 threads), `intel_idle`;
- Intel Coffee Lake Refresh (8 cores / 16 threads), `intel_idle`.

Loads of 20 s: *idle*; *timer*, `cyclictest -m -p 90 -t 4 -i 500`; *bursty*,
`stress-ng --cpu 2 --cpu-load 15` with `cyclictest -t 2 -i 1000` on other
CPUs. Two rounds, the governors in a shuffled order each round, Nap against
the `teo` of the same session. Power is the RAPL package counter over the
run. Medians below; every round is in
[`doc/results-v0.7.0.json`](doc/results-v0.7.0.json).

**Out of the box** (the driver's tables). Mean delay in µs, power in W, Nap / `teo`:

| machine | load | balanced: delay | balanced: power | performance: delay | performance: power |
|---|---|---:|---:|---:|---:|
| Zen 5 | idle | | 10.51 / 10.35 | | 10.56 / 10.40 |
| | timer | 4.6 / 9.6 | 11.50 / 11.21 | 5.9 / 9.5 | 11.89 / 11.10 |
| | bursty | 10.8 / 9.5 | 12.13 / 11.78 | 9.2 / 9.5 | 12.05 / 11.68 |
| Comet Lake-Y | idle | | 0.48 / 0.48 | | 0.73 / 0.46 |
| | timer | 33 / 87 | 2.94 / 3.28 | 19 / 99 | 4.12 / 3.15 |
| | bursty | 45 / 99 | 4.34 / 4.83 | 24 / 94 | 4.18 / 4.09 |
| Coffee Lake Refresh | idle | | 7.32 / 7.31 | | 7.32 / 7.31 |
| | timer | 34 / 54 | 7.39 / 7.34 | 17 / 52 | 7.43 / 7.34 |
| | bursty | 36 / 62 | 7.35 / 7.30 | 16 / 54 | 7.33 / 7.32 |

**With a calibration** the mean delay was 2.3–7.9× shorter than `teo`'s, at
−22 % to +6 % power. The calibration kit is not in this repository.

![Nap with calibrated tables against teo](doc/perf-cal.svg)

![What Nap buys and pays against teo](doc/tradeoff.svg)

*Every comparison at once: how many times shorter the mean delay (up)
against how much more power (right). Above the line Nap is faster, left of
it Nap uses less power.*

## The model

For the full derivation see `drivers/cpuidle/governors/nap/README.md` in the
patch.

```mermaid
flowchart LR
  IN["at idle entry:<br/>time since each source<br/>last arrived, timer,<br/>recent history"] --> H["arrival rate of each source<br/>(learned histogram ×<br/>learned correction)"]
  H --> Q["q_b: chance the first surprise<br/>comes in time bin b<br/>q_T: the timer comes first"]
  T["tables E, X per plan and bin<br/>(from the driver or a calibration;<br/>exit delays learned)"] --> J
  Q --> J["J(plan) for every plan"]
  U["u: share of wakeups<br/>a user task waits for"] --> J
  J --> OUT["cheapest plan:<br/>state, promotion, refresh,<br/>prewake"]
```

```mermaid
sequenceDiagram
  participant K as scheduler
  participant N as Nap
  participant C as CPU
  K->>N: idle entry
  N->>N: learn from the period that just ended
  N->>N: predict, cost every plan, take the cheapest
  N->>C: enter the plan's first state
  opt promotion, refresh or prewake
    C-->>N: Nap's own timer fires
    N->>C: go deeper, refresh, or poll until the timer
  end
  C-->>K: interrupt, remote wakeup or timer
  K-->>N: does a user task run next?
```

**Cost of a plan.** With $q_b$ the chance that the first surprise comes in
time bin $b$, $q_T$ the chance that the timer comes first, $E$ and $X$ the
plan's energy and exit delay from the tables, $u$ the share of wakeups a
user task waits for, and $\lambda$ the price of a µs of waiting (the
profile's weight times the tables' unit):

$$
J(\text{plan}) \;=\; \sum_b q_b\,\bigl(E_b + \lambda\,u\,X_b\bigr) \;+\; q_T\,\bigl(E_T + \lambda\,u_T\,X_T\bigr)
$$

The tables do not depend on the prediction or on $\lambda$, so each plan
costs one dot product of 27 numbers.

**Prediction.** Each source $s$ (device interrupts, remote wakeups) has an
arrival rate $h_s$ by its age $a_s$, the time since it last arrived, scaled
by a correction $c$ learned online from what is known at entry:

$$
h_s(t) = r_s(a_s + t)\,e^{\,c_s(t)},\qquad
q_b = e^{-H_{<b}} - e^{-H_{\le b}}
$$

where $H$ is the integral of $\sum_s h_s$ up to that bin. Timers are not
predicted: a period that a timer ends only says that nothing arrived before
it. Learning maximises the likelihood of what was observed.

![Predicting only the surprises](doc/prediction.svg)

*Counting timers as arrivals, as predicting "the idle length" does, is the
largest error.*

**Prewake.** With the exit delay $X$ at the timer and $P$ the cost of
polling, waking a lead $l$ early costs $P\,\mathbb{E}[(l-X)^+] + \lambda
u_T\,\mathbb{E}[(X-l)^+]$, least where $\Pr(X > l) = P / (P + \lambda u_T)$.

![Waking early for a known timer](doc/prewake.svg)

**Cost.** About 0.18 µs to plan and 0.10 µs to learn per idle entry (AVX2,
measured in user space on a Ryzen 7 7840HS).

## Tunables

Under `/sys/devices/system/cpu/nap/`:

| file | default | meaning |
|---|---|---|
| `power_profile` | `auto` | `performance`, `balanced`, `powersave` or `auto` |
| `latency_weight_{performance,balanced,powersave}_milli` | 57143, 3000, 2143 | each profile's weight × 1000 |
| `correction` | `linear` | `linear`, `nn` or `none` |
| `prewake` | 1 | 0: never leave a state before the timer |
| `tables` | from the driver | load calibrated tables |
| `structure`, `latency`, `stats` | | states and plans, learned exit delays, counters |
| `max_simd` | highest passing | `scalar`, `sse2`, `avx2`, `avx512` |

The full list is in the in-tree README.

## Tools

`tools/` is for v0.6.x (it saves the network weights v0.7 no longer has).
