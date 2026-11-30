# Cellular automata model of infectious disease spread

A Python simulation of how an infection moves through a population over 350 days. Each cell in a grid is a person, and each person is in one of seven health states. At every time step, cells update based on their neighbors and a set of probabilities for infection, recovery, and death.

![Infection spreading across the grid](infection_simulation.gif)

![Infection spreading across the grid](infection_simulation.gif)

## What's in the model

People move between states over the course of the simulation instead of the usual three (susceptible, infected, recovered).

Standard models only look at the 4 or 8 adjacent cells. This one combines von Neumann and diagonal neighbors and reaches out two cells, so infection can jump a bit further. It's a rough stand-in for people who travel or have more contacts.

![12-cell neighborhood](neighborhood_diagram.png)

Partway through the run the simulation can introduce:
- a viral mutation that changes transmission
- a vaccine rollout
- an antiviral treatment
- a second wave

These are there to see how timing changes the curve. A vaccine that arrives a few weeks earlier looks very different from one that arrives after the peak.

## Output

- Population counts for each health state over time
- Snapshots of the grid at chosen days
- An animated GIF of the full run, made with Matplotlib

![Population in each health state over time](temporal_evolution.png)

![Grid snapshots](snapshots.png)

## Running it

```bash
git clone https://github.com/aashmaig/cellular-automata-epidemic.git
cd cellular-automata-epidemic
pip install numpy matplotlib
python cellular_automata.py
```

Model parameters (grid size, probabilities, event days) are set at the top of the main script.

## Limitations

It's a teaching model. People don't move around the grid, the probabilities are chosen rather than fit to real outbreak data, and the scripted events happen on fixed days instead of responding to case counts.

## Team

Ahmed Ashmaig, Kushaan Sharma, Ian Vuong, Adham Elhawary, Landon Lau
