"""
Diagnostic tool to analyze signal quality issues in your MIMO system
This will help identify problems with your BladeRF setup
"""

import numpy as np
import matplotlib.pyplot as plt
import os

def parse_complex_csv(filename):
    """Parse complex IQ data from CSV"""
    if not os.path.exists(filename):
        print(f"ERROR: File not found: {filename}")
        return None
        
    complex_data = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.replace('i', '').replace('+', ' ').split()
                if len(parts) >= 2:
                    try:
                        real = float(parts[0])
                        imag = float(parts[1])
                        complex_data.append(complex(real, imag))
                    except ValueError:
                        continue
    return np.array(complex_data)

def diagnose_signal_quality(passive_rx, tx_signal, rx_signal):
    """
    Comprehensive signal quality diagnosis
    """
    print("\n" + "="*70)
    print("SIGNAL QUALITY DIAGNOSTIC REPORT")
    print("="*70)
    
    # 1. Power Analysis
    print("\n### POWER ANALYSIS ###")
    
    passive_power = np.mean(np.abs(passive_rx)**2)
    tx_power = np.mean(np.abs(tx_signal)**2)
    rx_power = np.mean(np.abs(rx_signal)**2)
    
    print(f"\nAbsolute Power Levels:")
    print(f"  Passive RX (noise floor):  {10*np.log10(passive_power + 1e-12):.2f} dBm (relative)")
    print(f"  TX Signal:                 {10*np.log10(tx_power + 1e-12):.2f} dBm (relative)")
    print(f"  RX Signal:                 {10*np.log10(rx_power + 1e-12):.2f} dBm (relative)")
    
    # 2. Signal Statistics
    print(f"\n### MAGNITUDE STATISTICS ###")
    
    datasets = {
        "Passive RX": passive_rx,
        "TX Signal": tx_signal,
        "RX Signal": rx_signal
    }
    
    for name, data in datasets.items():
        mag = np.abs(data)
        print(f"\n{name}:")
        print(f"  Mean:   {np.mean(mag):.6f}")
        print(f"  Median: {np.median(mag):.6f}")
        print(f"  Std:    {np.std(mag):.6f}")
        print(f"  Max:    {np.max(mag):.6f}")
        print(f"  Min:    {np.min(mag):.6f}")
        print(f"  PAPR:   {np.max(mag)/np.mean(mag):.2f}")
    
    # 3. Critical Issue Detection
    print(f"\n### CRITICAL ISSUES DETECTED ###")
    
    issues = []
    
    # Issue 1: Negative SNR
    snr_db = 10 * np.log10((rx_power / passive_power))
    if snr_db < 0:
        issues.append(f"❌ NEGATIVE SNR: {snr_db:.2f} dB")
        issues.append("   → RX signal is WEAKER than noise floor!")
        issues.append("   → Possible causes:")
        issues.append("      • TX power too low")
        issues.append("      • Poor antenna coupling")
        issues.append("      • Timing misalignment (TX/RX not synchronized)")
        issues.append("      • Wrong frequency or bandwidth settings")
    
    # Issue 2: TX signal much stronger than RX
    tx_rx_ratio = tx_power / rx_power
    if tx_rx_ratio > 100:  # More than 20 dB difference
        issues.append(f"\n❌ EXCESSIVE PATH LOSS: {10*np.log10(tx_rx_ratio):.2f} dB")
        issues.append("   → TX is much stronger than RX")
        issues.append("   → Possible causes:")
        issues.append("      • Antennas not connected")
        issues.append("      • Large distance between TX and RX")
        issues.append("      • Antenna polarization mismatch")
        issues.append("      • Cables/connectors damaged")
    
    # Issue 3: RX weaker than noise floor
    if rx_power < passive_power:
        issues.append(f"\n❌ RX WEAKER THAN NOISE: RX is {10*np.log10(rx_power/passive_power):.2f} dB below noise")
        issues.append("   → This should not happen in a working system!")
        issues.append("   → Possible causes:")
        issues.append("      • TX was off during RX capture")
        issues.append("      • Severe timing misalignment")
        issues.append("      • Wrong RX gain settings")
    
    # Issue 4: TX signal clipping
    tx_max = np.max(np.abs(tx_signal))
    if tx_max > 1.0:
        issues.append(f"\n⚠️  TX SIGNAL CLIPPING: Peak magnitude = {tx_max:.2f}")
        issues.append("   → Signal exceeds normalized range")
        issues.append("   → Will cause distortion and interference")
        issues.append("   → Solution: Reduce TX gain or normalize signal")
    
    # Issue 5: DC offset
    for name, data in datasets.items():
        dc_i = np.mean(data.real)
        dc_q = np.mean(data.imag)
        dc_mag = np.sqrt(dc_i**2 + dc_q**2)
        sig_rms = np.sqrt(np.mean(np.abs(data)**2))
        
        if dc_mag > 0.1 * sig_rms:
            issues.append(f"\n⚠️  SIGNIFICANT DC OFFSET in {name}")
            issues.append(f"   → I offset: {dc_i:.6f}, Q offset: {dc_q:.6f}")
            issues.append(f"   → This is {dc_mag/sig_rms*100:.1f}% of signal RMS")
            issues.append("   → Apply DC offset calibration")
    
    if len(issues) == 0:
        print("\n✅ No critical issues detected!")
    else:
        for issue in issues:
            print(issue)
    
    # 4. Recommendations
    print(f"\n### RECOMMENDATIONS FOR YOUR THESIS ###")
    print("\n1. Hardware Configuration:")
    print("   - Verify BladeRF TX gain settings (try increasing TX power)")
    print("   - Check RX gain settings (may need to increase)")
    print("   - Ensure antennas are properly connected")
    print("   - Minimize distance between TX and RX antennas for testing")
    
    print("\n2. Timing Synchronization:")
    print("   - Verify TX and RX are time-synchronized")
    print("   - Check for timing offset in your data collection")
    print("   - Consider using timestamps or triggers")
    
    print("\n3. For Your Thesis:")
    print("   - Document these signal quality issues")
    print("   - Show before/after calibration results")
    print("   - Discuss impact on beamforming performance")
    print("   - Include troubleshooting steps in methodology")
    
    print("\n4. Signal Processing:")
    print("   - Apply DC offset removal (essential)")
    print("   - Normalize TX signal to prevent clipping")
    print("   - Consider filtering if noise is broadband")
    print("   - Implement AGC (Automatic Gain Control)")
    
    return snr_db

def create_diagnostic_plots(passive_rx, tx_signal, rx_signal, output_dir="diagnostic_plots"):
    """
    Create diagnostic visualization plots
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Plot 1: Power comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Magnitude histograms
    axes[0, 0].hist(np.abs(passive_rx), bins=100, alpha=0.7, label='Passive RX', density=True)
    axes[0, 0].hist(np.abs(rx_signal), bins=100, alpha=0.7, label='RX Signal', density=True)
    axes[0, 0].set_xlabel('Magnitude')
    axes[0, 0].set_ylabel('Probability Density')
    axes[0, 0].set_title('Magnitude Distribution Comparison')
    axes[0, 0].legend()
    axes[0, 0].set_yscale('log')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Power over time
    window = 1000
    passive_power_time = [np.mean(np.abs(passive_rx[i:i+window])**2) 
                          for i in range(0, len(passive_rx)-window, window)]
    rx_power_time = [np.mean(np.abs(rx_signal[i:i+window])**2) 
                     for i in range(0, len(rx_signal)-window, window)]
    
    axes[0, 1].plot(10*np.log10(np.array(passive_power_time) + 1e-12), 
                    label='Passive RX', alpha=0.7)
    axes[0, 1].plot(10*np.log10(np.array(rx_power_time) + 1e-12), 
                    label='RX Signal', alpha=0.7)
    axes[0, 1].set_xlabel('Time Window')
    axes[0, 1].set_ylabel('Power (dB)')
    axes[0, 1].set_title('Power Over Time')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Constellation diagrams
    sample_size = min(5000, len(rx_signal))
    axes[1, 0].scatter(rx_signal[:sample_size].real, rx_signal[:sample_size].imag, 
                       s=1, alpha=0.3, label='RX Signal')
    axes[1, 0].scatter(passive_rx[:sample_size].real, passive_rx[:sample_size].imag, 
                       s=1, alpha=0.3, label='Passive RX')
    axes[1, 0].set_xlabel('I')
    axes[1, 0].set_ylabel('Q')
    axes[1, 0].set_title('Constellation Comparison')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].axis('equal')
    
    # TX signal magnitude
    axes[1, 1].plot(np.abs(tx_signal[:1000]))
    axes[1, 1].axhline(1.0, color='r', linestyle='--', label='Clipping threshold')
    axes[1, 1].set_xlabel('Sample')
    axes[1, 1].set_ylabel('Magnitude')
    axes[1, 1].set_title('TX Signal Magnitude (first 1000 samples)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'diagnostic_overview.png'), dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved diagnostic plots to: {output_dir}/")
    
    return fig

# ============================================================
# MAIN DIAGNOSTIC SCRIPT
# ============================================================

if __name__ == "__main__":
    print("="*70)
    print("MIMO BEAMFORMING SIGNAL QUALITY DIAGNOSTICS")
    print("="*70)
    
    # Load data
    base_path = "/home/mau/mimo_bayesian/CSV_conversion/"
    
    print("\nLoading data files...")
    passive_rx = parse_complex_csv(os.path.join(base_path, "passivetest_rx only1.csv"))
    tx_signal = parse_complex_csv(os.path.join(base_path, "txrx1_tx_Sam.csv"))
    rx_signal = parse_complex_csv(os.path.join(base_path, "txrx1_rx_Sam.csv"))
    
    if passive_rx is None or tx_signal is None or rx_signal is None:
        print("ERROR: Could not load data files!")
        exit(1)
    
    print(f"✓ Loaded {len(passive_rx)} passive RX samples")
    print(f"✓ Loaded {len(tx_signal)} TX samples")
    print(f"✓ Loaded {len(rx_signal)} RX samples")
    
    # Run diagnostics
    snr_db = diagnose_signal_quality(passive_rx, tx_signal, rx_signal)
    
    # Create plots
    fig = create_diagnostic_plots(passive_rx, tx_signal, rx_signal)
    
    print("\n" + "="*70)
    print("DIAGNOSIS COMPLETE")
    print("="*70)
    print("\nKey Finding: Your RX signal is too weak!")
    print(f"SNR: {snr_db:.2f} dB (should be > 10 dB for good beamforming)")
    print("\nNext steps:")
    print("1. Check your BladeRF TX/RX gain settings")
    print("2. Verify antenna connections")
    print("3. Ensure TX and RX are time-synchronized")
    print("4. Consider collecting new data with proper gains")
    
    plt.show()