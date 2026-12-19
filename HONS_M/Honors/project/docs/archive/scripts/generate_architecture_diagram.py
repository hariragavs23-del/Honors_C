"""
Generate System Architecture Diagram for IEEE Paper
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib
matplotlib.use('Agg')

fig, ax = plt.subplots(1, 1, figsize=(10, 6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)
ax.axis('off')

# Colors
client_color = '#E8F4F8'
agent_color = '#FFE6E6'
privacy_color = '#FFF4E6'
server_color = '#E8F8E8'
arrow_color = '#333333'

# Title
ax.text(5, 5.7, 'Adaptive Privacy-Preserving Federated Learning Architecture', 
        ha='center', fontsize=14, fontweight='bold')

# ===== Federated Clients (Left) =====
client_y_positions = [4.5, 3.5, 2.5, 1.5, 0.5]
for i, y_pos in enumerate(client_y_positions):
    # Client box
    box = FancyBboxPatch((0.2, y_pos-0.3), 1.5, 0.6, 
                          boxstyle="round,pad=0.05", 
                          edgecolor='#2E86AB', facecolor=client_color, linewidth=2)
    ax.add_patch(box)
    ax.text(0.95, y_pos, f'Client {i+1}\n(Local Data)', 
            ha='center', va='center', fontsize=9)

# Add "..." to indicate more clients
ax.text(0.95, client_y_positions[-1] - 0.8, '...', 
        ha='center', va='center', fontsize=16, fontweight='bold')
ax.text(0.95, client_y_positions[-1] - 1.2, '10 Clients Total', 
        ha='center', va='center', fontsize=8, style='italic')

# ===== DQN Agent (Center-Top) =====
agent_box = FancyBboxPatch((3.5, 3.8), 3, 1.5, 
                           boxstyle="round,pad=0.1", 
                           edgecolor='#D62828', facecolor=agent_color, linewidth=2)
ax.add_patch(agent_box)
ax.text(5, 5, 'Deep Q-Network Agent', ha='center', fontweight='bold', fontsize=11)
ax.text(5, 4.6, 'State: [acc, privacy, threat, skew, progress]', 
        ha='center', fontsize=8, style='italic')
ax.text(5, 4.3, 'Action: Select ε ∈ {0.1, 0.5, 1.0, 2.0, 5.0}', 
        ha='center', fontsize=8, style='italic')
ax.text(5, 4.0, 'Policy: π(s) → a via Q-network', 
        ha='center', fontsize=8, style='italic')

# ===== Privacy Mechanism (Center-Bottom) =====
privacy_box = FancyBboxPatch((3.5, 1.8), 3, 1.2, 
                             boxstyle="round,pad=0.1", 
                             edgecolor='#F77F00', facecolor=privacy_color, linewidth=2)
ax.add_patch(privacy_box)
ax.text(5, 2.7, 'Differential Privacy Mechanism', ha='center', fontweight='bold', fontsize=11)
ax.text(5, 2.4, 'Gaussian Noise: N(0, σ²)', ha='center', fontsize=9)
ax.text(5, 2.1, 'σ = √(2ln(1.25/δ)) · C / ε', ha='center', fontsize=8, style='italic')

# ===== Central Server (Right) =====
server_box = FancyBboxPatch((8, 2.3), 1.6, 1.5, 
                            boxstyle="round,pad=0.1", 
                            edgecolor='#06A77D', facecolor=server_color, linewidth=2)
ax.add_patch(server_box)
ax.text(8.8, 3.4, 'Central', ha='center', fontweight='bold', fontsize=11)
ax.text(8.8, 3.1, 'Server', ha='center', fontweight='bold', fontsize=11)
ax.text(8.8, 2.7, 'FedAvg', ha='center', fontsize=9, style='italic')
ax.text(8.8, 2.5, 'Global Model', ha='center', fontsize=8)

# ===== Arrows =====
# Clients to Privacy Mechanism
for y_pos in client_y_positions[:3]:  # Show 3 representative arrows
    arrow = FancyArrowPatch((1.7, y_pos), (3.5, 2.4),
                           arrowstyle='->', mutation_scale=15, 
                           linewidth=1.5, color=arrow_color, alpha=0.7)
    ax.add_patch(arrow)

# Label for client arrows
ax.text(2.5, 3.5, 'Gradients', ha='center', fontsize=8, 
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

# Privacy Mechanism to Server
arrow = FancyArrowPatch((6.5, 2.4), (8.0, 3.0),
                       arrowstyle='->', mutation_scale=20, 
                       linewidth=2, color=arrow_color)
ax.add_patch(arrow)
ax.text(7.2, 2.9, 'Noisy\nGradients', ha='center', fontsize=8,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

# Server back to Clients (Global Model)
arrow = FancyArrowPatch((8.0, 2.5), (1.7, 1.8),
                       arrowstyle='->', mutation_scale=20, 
                       linewidth=2, color='#D62828', linestyle='--')
ax.add_patch(arrow)
ax.text(5, 0.9, 'Updated Global Model', ha='center', fontsize=8, color='#D62828',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

# DQN Agent to Privacy Mechanism (Epsilon Selection)
arrow = FancyArrowPatch((5.0, 3.8), (5.0, 3.0),
                       arrowstyle='->', mutation_scale=20, 
                       linewidth=2.5, color='#D62828')
ax.add_patch(arrow)
ax.text(5.8, 3.4, 'Select ε', ha='center', fontsize=9, color='#D62828', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))

# Server to DQN Agent (State Feedback)
arrow = FancyArrowPatch((8.0, 3.8), (6.5, 4.5),
                       arrowstyle='->', mutation_scale=15, 
                       linewidth=1.5, color='#06A77D', linestyle='--')
ax.add_patch(arrow)
ax.text(7.5, 4.4, 'State', ha='center', fontsize=8, color='#06A77D',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

# ===== Legend =====
legend_elements = [
    mpatches.Patch(facecolor=client_color, edgecolor='#2E86AB', label='Federated Clients'),
    mpatches.Patch(facecolor=agent_color, edgecolor='#D62828', label='RL Agent'),
    mpatches.Patch(facecolor=privacy_color, edgecolor='#F77F00', label='Privacy Layer'),
    mpatches.Patch(facecolor=server_color, edgecolor='#06A77D', label='Central Server')
]
ax.legend(handles=legend_elements, loc='lower center', ncol=4, 
         frameon=True, fontsize=8, bbox_to_anchor=(0.5, -0.08))

plt.tight_layout()

# Save
plt.savefig('system_architecture_diagram.pdf', dpi=300, bbox_inches='tight')
plt.savefig('system_architecture_diagram.png', dpi=300, bbox_inches='tight')

print("✅ System architecture diagram generated:")
print("   - system_architecture_diagram.pdf")
print("   - system_architecture_diagram.png")
