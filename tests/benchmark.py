import os
import sys
import time
import gc
import torch
import pandas as pd
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from diff_render import load_scene_from_xml, PathTracer, PRBPathTracer, RBPathTracer


def reset_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def get_vram_usage():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 2)  # MB
    return 0.0


METHODS = {
    'AD': 'Automatic Differentiation',
    'PRB': 'Path Replay Backpropagation',
    'RB': 'Radiative Backpropagation',
}

THEMES = {
    'light': {
        'text': '#1d1d1f',
        'grid': '#d8d8de',
        'bars': ['#257de0', '#f47230', '#00b894'],
    },
    'dark': {
        'text': '#e3e3e8',
        'grid': '#3a3a44',
        'bars': ['#338ced', '#e76624', '#00a888'],
    },
}


def plot_bars(ax, df, column, number_format, theme):
    """One group of bars per sample count, one bar per method."""
    bar_width = 0.25
    spacing = 0.27
    table = df.pivot(index='SPP', columns='Method', values=column)

    for i, (method, label) in enumerate(METHODS.items()):
        values = table[method]
        x = [group + (i - 1) * spacing for group in range(len(values))]
        bars = ax.bar(x, values, width=bar_width, color=theme['bars'][i], label=label)
        ax.bar_label(bars, fmt=number_format, padding=3, fontsize=9, color=theme['text'])

    ax.set_xticks(range(len(table)), table.index)
    ax.set_xlabel('Samples per pixel', color=theme['text'])
    ax.margins(y=0.1)

    ax.yaxis.set_major_formatter('{x:,.0f}')
    ax.grid(axis='y', color=theme['grid'], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=theme['text'])
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color(theme['grid'])


def plot_results(df, path, theme):
    """Plot memory and time for a single resolution."""
    fig, (ax_memory, ax_time) = plt.subplots(1, 2, figsize=(10, 4.2))

    plot_bars(ax_memory, df, 'VRAM (MB)', '{:,.0f}', theme)
    ax_memory.set_title('Peak memory (MB)', color=theme['text'], fontweight='bold', pad=12)

    plot_bars(ax_time, df, 'Time (s)', '{:.1f}', theme)
    ax_time.set_title('Time (seconds)', color=theme['text'], fontweight='bold', pad=12)

    handles, labels = ax_memory.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, labelcolor=theme['text'])
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=3)

    fig.savefig(path, transparent=True)
    plt.close(fig)


def save_figures(df):
    """Write the figure of the docs and the README, for light and dark pages."""
    df = df[df['Resolution'] == df['Resolution'].max()]

    for name, theme in THEMES.items():
        path = os.path.join(project_root, "docs", "images", f"benchmark_{name}.svg")
        plot_results(df, path, theme)
        print(f"Saved benchmark figure to: {path}")


def run_benchmark():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    scene_name = "box_cubes"

    scene_path = os.path.join(project_root, f'scenes/{scene_name}/{scene_name}.xml')
    if not os.path.exists(scene_path):
        scene_path = os.path.join(project_root, f'scenes/{scene_name}/scene.xml')

    resolutions = [64, 128, 256, 512]
    spps = [16, 64, 128]

    results = []

    print(f"Starting Benchmarks on device: {device}...")

    # --- Run Benchmarks ---
    for res in resolutions:
        for spp in spps:
            print(f"\nRes: {res}x{res} | SPP: {spp}")
            bench_methods = {
                'AD': PathTracer,
                'PRB': PRBPathTracer,
                'RB': RBPathTracer
            }
            
            for name, integrator_class in bench_methods.items():
                reset_memory()
                
                # Create it here, so that the samples stored by PRB are freed before RB runs
                integrator = integrator_class(max_depth=3, num_samples=spp)
                scene, cam, _ = load_scene_from_xml(scene_path, device=device, override_res=res)
                
                # Target something to require grad
                mesh = scene.get_mesh("red_cube")
                mesh_albedo = mesh.albedo.detach().clone().requires_grad_(True)
                mesh.albedo = mesh_albedo
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                start_time = time.time()
                
                # Full render + gradient pass
                if name == 'PRB':
                    img = integrator.sample_path(scene, cam, seed=42)
                    dL = torch.ones_like(img)
                    integrator.sample_adjoint(scene, cam, img, dL)
                elif name == 'RB':
                    img = integrator.sample_path(scene, cam, seed=42)
                    dL = torch.ones_like(img)
                    integrator.radiative_backprop(scene, cam, dL)
                else:  # AD
                    torch.manual_seed(42)
                    img = integrator.sample(scene, cam)
                    dL = torch.ones_like(img)
                    (img * dL).sum().backward()
                    
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    
                elapsed_time = time.time() - start_time
                vram = get_vram_usage()
                
                results.append({
                    'Method': name,
                    'Resolution': res,
                    'SPP': spp,
                    'Time (s)': elapsed_time,
                    'VRAM (MB)': vram
                })
                
                print(f"  -> {name:<4}: Time = {elapsed_time:.2f}s, VRAM = {vram:.1f}MB")
                
                # Cleanup for next run to ensure accurate VRAM measurements
                del img, dL, scene, cam, mesh, mesh_albedo, integrator
                reset_memory()

    # --- Save Results to CSV and Display ---
    df = pd.DataFrame(results)

    # Output directories
    out_dir = os.path.join(project_root, "renders", scene_name, "benchmarks")
    tests_out_dir = current_dir
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, "benchmark_results.csv")
    tests_csv_path = os.path.join(tests_out_dir, "benchmark_results.csv")
    df.to_csv(csv_path, index=False)
    df.to_csv(tests_csv_path, index=False)
    print(f"\nSaved CSV results to:\n - {csv_path}\n - {tests_csv_path}")

    save_figures(df)

    return df


if __name__ == "__main__":
    run_benchmark()
