
"""
Cellular Automata
Topic: Infection Spread (inspired by Infection Bio War)
Authors: Ahmed Ashmaig, Kushaan Sharma, Ian Vuong, Adham Elhawary, Landon Lau

Biological Motivation:
    We wanted to model how a virus spreads through a population because
    it connects directly to real world events like COVID-19. The idea
    came from the mobile game Infection Bio War where you control a
    disease trying to infect the whole world. We thought it would be
    cool to flip that and actually simulate the biology behind it.

    Our model tracks how people move between states (healthy, infected,
    symptomatic, recovered, dead, vaccinated) over 350 days. We also
    added real events like mutations and vaccine rollouts to see how
    they change the outcome.

States:
    0 = Empty       (no one lives here)
    1 = Healthy     (susceptible to infection)
    2 = Infected    (has virus, not showing symptoms yet)
    3 = Symptomatic (showing symptoms, more dangerous)
    4 = Recovered   (beat the virus, some immunity)
    5 = Dead        (did not make it)
    6 = Vaccinated  (immune, very hard to infect)

Neighborhood:
    Custom - we combined Von Neumann r=1 (4 cardinal directions) with
    the 4 diagonals and then extended 2 steps out in each cardinal
    direction. This gives 12 neighbors total and means the virus can
    jump a bit further, like airborne transmission.

    Boundary condition: fixed - if a neighbor falls outside the grid
    we just ignore it (like the PPT showed us)

Time step: each iteration = 1 day, 350 days total
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.animation as animation
from matplotlib.colors import ListedColormap

ROWS = 40
COLS = 40
ITERATIONS = 350

# state numbers so we don't have to remember which number means what
EMPTY = 0
HEALTHY = 1
INFECTED = 2
SYMPTOMATIC = 3
RECOVERED = 4
DEAD = 5
VACCINATED = 6

# colors for plotting - one per state
COLORS = ['#E8E8E8', '#5DCAA5', '#EF9F27', '#E24B4A', '#7F77DD', '#888780', '#85B7EB']
LABELS = ['Empty', 'Healthy', 'Infected', 'Symptomatic', 'Recovered', 'Dead', 'Vaccinated']
CMAP = ListedColormap(COLORS)

# our custom neighborhood - 12 neighbors total
NEIGHBOR_OFFSETS = [(-1, 0), (1, 0), (0, -1),  (0, 1), (-1, -1),(-1, 1), (1, -1),(1, 1),(-2, 0),(2, 0),(0, -2),(0, 2)]

class Grid:
    # sets up the grid with all healthy people and a few infected in the center
    def __init__(self, rows, cols, seed=42):
        self.rows = rows
        self.cols = cols
        np.random.seed(seed)
        self.mesh = np.zeros((rows, cols), dtype=int)

        # fill the grid randomly - mostly healthy with a few empty spots
        for i in range(self.rows):
            for j in range(self.cols):
                roll = np.random.random()
                if roll < 0.03:
                    self.mesh[i][j] = EMPTY  #3% empty cells
                else:
                    self.mesh[i][j] = HEALTHY  # everyone else is healthy

        # seed patient zero cluster right in the middle
        mid_r = self.rows // 2
        mid_c = self.cols // 2
        self.mesh[mid_r][mid_c] = INFECTED
        self.mesh[mid_r - 1][mid_c] = INFECTED
        self.mesh[mid_r][mid_c + 1] = INFECTED

    # counts how many infected neighbors a cell has
    def count_infected_neighbors(self, row, col):
        total = 0
        for offset in NEIGHBOR_OFFSETS:
            nr = row + offset[0]
            nc = col + offset[1]
            # skip if neighbor is outside the grid (fixed boundary)
            if nr >= 0 and nr < self.rows and nc >= 0 and nc < self.cols:
                if self.mesh[nr][nc] == INFECTED or self.mesh[nr][nc] == SYMPTOMATIC:
                    total = total + 1
        return total

    # updates every cell in the grid by one day using the disease rules
    def update(self, infect_rate, death_rate, recovery_rate):
        new_mesh = self.mesh.copy()  # copy so all updates happen at the same time

        for i in range(self.rows):
            for j in range(self.cols):
                state = self.mesh[i][j]

                if state == HEALTHY:
                    ni = self.count_infected_neighbors(i, j)
                    if ni > 0:
                        # more infected neighbors = higher chance of catching it
                        chance = 1 - (1 - infect_rate) ** ni
                        if np.random.random() < chance:
                            new_mesh[i][j] = INFECTED

                elif state == INFECTED:
                    # infected either gets worse or starts recovering
                    if np.random.random() < 0.30:
                        new_mesh[i][j] = SYMPTOMATIC
                    elif np.random.random() < recovery_rate:
                        new_mesh[i][j] = RECOVERED

                elif state == SYMPTOMATIC:
                    # symptomatic can die or recover (recovery is harder)
                    if np.random.random() < death_rate:
                        new_mesh[i][j] = DEAD
                    elif np.random.random() < recovery_rate * 0.7:
                        new_mesh[i][j] = RECOVERED

                elif state == RECOVERED:
                    # tiny chance of losing immunity over time
                    if np.random.random() < 0.005:
                        new_mesh[i][j] = HEALTHY

                elif state == VACCINATED:
                    ni = self.count_infected_neighbors(i, j)
                    if ni > 0:
                        # vaccinated people are very hard to infect (12% of normal)
                        chance = 1 - (1 - infect_rate * 0.12) ** ni
                        if np.random.random() < chance:
                            new_mesh[i][j] = INFECTED

                # dead and empty cells dont do anything
        self.mesh = new_mesh  # replace old mesh with updated one


class Tracker:

    def __init__(self):
        # each list stores the daily count for one state
        self.healthy = []
        self.infected = []
        self.symptomatic = []
        self.recovered = []
        self.dead = []
        self.vaccinated = []

    # goes through the whole grid and counts each state
    def record(self, mesh):
        h = 0
        i = 0
        s = 0
        r = 0
        d = 0
        v = 0

        for row in range(ROWS):
            for col in range(COLS):
                cell = mesh[row][col]
                if cell == HEALTHY:
                    h = h + 1
                elif cell == INFECTED:
                    i = i + 1
                elif cell == SYMPTOMATIC:
                    s = s + 1
                elif cell == RECOVERED:
                    r = r + 1
                elif cell == DEAD:
                    d = d + 1
                elif cell == VACCINATED:
                    v = v + 1

        # append todays counts to each list
        self.healthy.append(h)
        self.infected.append(i)
        self.symptomatic.append(s)
        self.recovered.append(r)
        self.dead.append(d)
        self.vaccinated.append(v)

class Events:

    def __init__(self):
        # flags so each event only fires once
        self.mutated = False
        self.vaccinated = False
        self.antiviral = False
        self.second_wave = False
        self.log = []  # stores (day, label) for each event that fires

    # checks if any event should happen today and applies it
    def check_and_apply(self, day, mesh, infect_rate, death_rate, recovery_rate):

        # day 80 - virus mutates and gets more dangerous
        if day == 80 and self.mutated == False:
            self.mutated = True
            infect_rate = infect_rate * 1.6
            death_rate = death_rate * 2.5
            if infect_rate > 0.75:
                infect_rate = 0.75
            if death_rate > 0.20:
                death_rate = 0.20
            # half of recovered people get reinfected by the new strain
            for i in range(ROWS):
                for j in range(COLS):
                    if mesh[i][j] == RECOVERED:
                        if np.random.random() < 0.5:
                            mesh[i][j] = INFECTED
            self.log.append((day, 'Mutation'))
            print("  Day 80: MUTATION - virus got stronger, reinfecting recovered")

        # day 130 - vaccine rolls out to half the healthy population
        if day == 130 and self.vaccinated == False:
            self.vaccinated = True
            infect_rate = infect_rate * 0.50
            death_rate = death_rate * 0.40
            recovery_rate = recovery_rate * 1.50
            if infect_rate < 0.10:
                infect_rate = 0.10
            if death_rate < 0.02:
                death_rate = 0.02
            for i in range(ROWS):
                for j in range(COLS):
                    if mesh[i][j] == HEALTHY:
                        if np.random.random() < 0.50:
                            mesh[i][j] = VACCINATED
            self.log.append((day, 'Vaccine rollout'))
            print("  Day 130: VACCINE - 50% of healthy people vaccinated")

        # day 200 - new antiviral drug doubles recovery rate
        if day == 200 and self.antiviral == False:
            self.antiviral = True
            recovery_rate = recovery_rate * 2.0
            if recovery_rate > 0.40:
                recovery_rate = 0.40
            self.log.append((day, 'Antiviral treatment'))
            print("Day 200: ANTIVIRAL - new drug, recovery rate doubled")

        # day 260 - second wave from a new variant
        if day == 260 and self.second_wave == False:
            self.second_wave = True
            infect_rate = infect_rate * 1.3
            if infect_rate > 0.55:
                infect_rate = 0.55
            for i in range(ROWS):
                for j in range(COLS):
                    if mesh[i][j] == HEALTHY:
                        if np.random.random() < 0.12:
                            mesh[i][j] = INFECTED
            self.log.append((day, 'Second wave'))
            print("  Day 260: SECOND WAVE - new variant detected")

        # return the updated parameters so the main loop can use them
        return infect_rate, death_rate, recovery_rate

# draws what the neighborhood looks like so we can show it in the presentation
def plot_neighborhood():
    size = 7
    center = size // 2
    disp = np.zeros((size, size))

    for offset in NEIGHBOR_OFFSETS:
        nr = center + offset[0]
        nc = center + offset[1]
        if nr >= 0 and nr < size and nc >= 0 and nc < size:
            disp[nr][nc] = 1  # mark neighbor cells

    disp[center][center] = 2  # mark the center cell differently

    cmap_n = ListedColormap(['#F1EFE8', '#5DCAA5', '#E24B4A'])
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(disp, cmap=cmap_n, vmin=0, vmax=2)

    # label each cell so its clear whats what
    for r in range(size):
        for c in range(size):
            if disp[r][c] == 2:
                ax.text(c, r, 'CELL', ha='center', va='center', fontsize=9, fontweight='bold', color='white')
            elif disp[r][c] == 1:
                ax.text(c, r, 'N', ha='center', va='center', fontsize=10, fontweight='bold', color='white')

    ax.set_xticks(np.arange(-0.5, size, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, size, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='both', bottom=False, left=False, labelbottom=False, labelleft=False)
    ax.set_title('Custom Neighborhood (12 neighbors)\nVon Neumann r=1 + Diagonals + Cardinal r=2', fontsize=11)

    patches = [
        mpatches.Patch(color='#E24B4A', label='Center cell'),
        mpatches.Patch(color='#5DCAA5', label='Neighbors'),
        mpatches.Patch(color='#F1EFE8', label='Outside'),
    ]
    ax.legend(handles=patches, loc='lower center', bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=9)
    plt.tight_layout()
    plt.savefig('neighborhood_diagram.png', dpi=120, bbox_inches='tight')
    plt.close()
    print("  Saved: neighborhood_diagram.png")


# plots the grid at specific days so we can see how it evolved
def plot_snapshots(snapshots):
    days_to_show = sorted(snapshots.keys())
    patches = [mpatches.Patch(color=COLORS[i], label=LABELS[i]) for i in range(7)]

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()  # easier to loop over

    for idx in range(len(days_to_show)):
        day = days_to_show[idx]
        ax = axes[idx]
        ax.imshow(snapshots[day], cmap=CMAP, vmin=0, vmax=6)
        ax.set_title('Day ' + str(day), fontsize=13, fontweight='bold')
        ax.set_xlabel('Column')
        ax.set_ylabel('Row')

    # hide leftover empty subplots
    for idx in range(len(days_to_show), len(axes)):
        axes[idx].set_visible(False)

    fig.legend(handles=patches, loc='lower center', ncol=7, fontsize=10, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle('Infection Grids', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0.07, 1, 0.95])
    plt.savefig('snapshots.png', dpi=120, bbox_inches='tight')
    plt.close()
    print("  Saved: snapshots.png")


# plots how each population changes over the 350 days
def plot_temporal(tracker, event_log):
    days_axis = list(range(1, ITERATIONS + 1))

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(days_axis, tracker.healthy, color='#5DCAA5', linewidth=2, label='Healthy')
    ax.plot(days_axis, tracker.infected, color='#EF9F27', linewidth=2, label='Infected')
    ax.plot(days_axis, tracker.symptomatic, color='#E24B4A', linewidth=2, label='Symptomatic')
    ax.plot(days_axis, tracker.recovered, color='#7F77DD', linewidth=2, label='Recovered')
    ax.plot(days_axis, tracker.dead, color='#888780', linewidth=2, label='Dead')
    ax.plot(days_axis, tracker.vaccinated, color='#85B7EB', linewidth=2, label='Vaccinated')

    # vertical dashed lines to mark when each event happened
    for event_day, event_label in event_log:
        ax.axvline(x=event_day, color='black', linestyle=':', linewidth=1, alpha=0.5)
        ax.text(event_day + 2, 100, event_label, fontsize=8, color='black', rotation=90)

    ax.set_xlabel('Day', fontsize=12)
    ax.set_ylabel('Number of Individuals', fontsize=12)
    ax.set_title('Number of Individuals in Each State Over Time', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2)
    ax.set_xlim(0, ITERATIONS)
    ax.set_ylim(0, ROWS * COLS)

    plt.tight_layout()
    plt.savefig('temporal_evolution.png', dpi=120, bbox_inches='tight')
    plt.close()
    print("  Saved: temporal_evolution.png")


def make_gif(all_grids, event_log):
    # put events in a dictionary so we can look them up by day
    event_dict = {}
    for event_day, event_label in event_log:
        event_dict[event_day] = event_label

    # only use every 3rd frame so the file isnt huge
    frame_indices = list(range(0, len(all_grids), 3))

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(all_grids[0], cmap=CMAP, vmin=0, vmax=6)
    title = ax.set_title('Day 0', fontsize=13, fontweight='bold')
    msg = ax.text(0.5, -0.06, '', transform=ax.transAxes, ha='center', fontsize=9, color='#993C1D')

    patches = [mpatches.Patch(color=COLORS[i], label=LABELS[i]) for i in range(7)]
    ax.legend(handles=patches, loc='upper right', fontsize=7, bbox_to_anchor=(1.38, 1.0))
    ax.set_xlabel('Column')
    ax.set_ylabel('Row')

    # this function runs once per frame and updates what we see
    def update_frame(frame_num):
        tick = frame_indices[frame_num]
        im.set_data(all_grids[tick])
        title.set_text('Day ' + str(tick))
        if tick in event_dict:
            msg.set_text(event_dict[tick])  # show event name when it happens
        else:
            msg.set_text('')
        return [im, title, msg]

    ani = animation.FuncAnimation(fig, update_frame, frames=len(frame_indices), interval=360)
    ani.save('infection_simulation.gif', writer='pillow', fps=4, dpi=90)
    plt.close()
    print("  Saved: infection_simulation.gif")


print("Starting simulation...")

# create the grid, tracker, and events objects
grid = Grid(ROWS, COLS)
tracker = Tracker()
events = Events()

# store grid at specific days for the snapshot figure
snapshot_days = [0, 50, 80, 130, 200, 260, 350]
snapshots = {}
snapshots[0] = grid.mesh.copy()  # save day 0 before anything happens

# store every frame for the GIF
all_grids = []
all_grids.append(grid.mesh.copy())

# starting disease parameters
infect_rate = 0.35
death_rate = 0.04
recovery_rate = 0.12

# main loop - run one day at a time
for day in range(1, ITERATIONS + 1):

    # check if any event fires today and update parameters if so
    infect_rate, death_rate, recovery_rate = events.check_and_apply(
        day, grid.mesh, infect_rate, death_rate, recovery_rate
    )

    # update every cell in the grid by one day
    grid.update(infect_rate, death_rate, recovery_rate)

    # record how many of each state exist today
    tracker.record(grid.mesh)

    # save snapshot if today is one of our snapshot days
    if day in snapshot_days:
        snapshots[day] = grid.mesh.copy()

    # save every frame for the gif
    all_grids.append(grid.mesh.copy())

print("Simulation done!")
print("")

# now make all the figures
print("Making figures...")
plot_neighborhood()
plot_snapshots(snapshots)
plot_temporal(tracker, events.log)

print("Making GIF...")
make_gif(all_grids, events.log)

print("")
print("All done! Files saved:")
print("  neighborhood_diagram.png")
print("  snapshots.png")
print("  temporal_evolution.png")
print("  infection_simulation.gif")