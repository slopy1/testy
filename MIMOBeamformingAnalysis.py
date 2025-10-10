import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import seaborn as sns
import os

class MIMOBeamformingAnalysis:
    """
    Advanced MIMO Beamforming Analysis for BladeRF/AD9361
    """
    
    def __init__(self, sample_rate=5e6, center_freq=2.4e9):
        self.fs = sample_rate
        self.fc = center_freq
        self.c = 3e8  # Speed of light
        self.wavelength = self.c / self.fc
        
    def parse_complex_csv(self, filename):
        """Parse complex IQ data from CSV"""
        # Check if file exists
        if not os.path.exists(filename):
            print(f"ERROR: File not found: {filename}")
            print(f"Current directory: {os.getcwd()}")
            print(f"Please check the file path!")
            return None
            
        complex_data = []
        with open(filename, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    # Handle different formats
                    parts = line.replace('i', '').replace('+', ' ').split()
                    if len(parts) >= 2:
                        try:
                            real = float(parts[0])
                            imag = float(parts[1])
                            complex_data.append(complex(real, imag))
                        except ValueError:
                            continue  # Skip malformed lines
        
        if len(complex_data) == 0:
            print(f"WARNING: No valid data found in {filename}")
            return None
            
        return np.array(complex_data)
    
    def preprocess_signal(self, data, remove_dc=True, normalize=True):
        """
        Preprocess IQ data: DC removal, normalization
        """
        if data is None:
            return None
            
        processed = data.copy()
        
        # Remove DC offset
        if remove_dc:
            dc_i = np.mean(processed.real)
            dc_q = np.mean(processed.imag)
            processed = processed - complex(dc_i, dc_q)
            print(f"DC Offset removed - I: {dc_i:.6f}, Q: {dc_q:.6f}")
        
        # Normalize
        if normalize:
            max_mag = np.max(np.abs(processed))
            if max_mag > 0:
                processed = processed / max_mag
                print(f"Signal normalized - Max magnitude was: {max_mag:.6f}")
        
        return processed
    
    def estimate_snr(self, signal_data, noise_data):
        """
        Estimate Signal-to-Noise Ratio
        """
        signal_power = np.mean(np.abs(signal_data)**2)
        noise_power = np.mean(np.abs(noise_data)**2)
        snr_linear = signal_power / noise_power
        snr_db = 10 * np.log10(snr_linear)
        
        print(f"\nSNR Analysis:")
        print(f"  Signal Power: {10*np.log10(signal_power):.2f} dB")
        print(f"  Noise Power: {10*np.log10(noise_power):.2f} dB")
        print(f"  SNR: {snr_db:.2f} dB")
        
        return snr_db
    
    def estimate_channel(self, tx_data, rx_data):
        """
        Simple channel estimation using cross-correlation
        """
        # Align signals to same length
        min_len = min(len(tx_data), len(rx_data))
        tx = tx_data[:min_len]
        rx = rx_data[:min_len]
        
        # Cross-correlation to find channel impulse response
        correlation = np.correlate(rx, tx, mode='same')
        
        # Find peak (timing offset)
        peak_idx = np.argmax(np.abs(correlation))
        timing_offset = peak_idx - len(correlation)//2
        
        # Estimate channel coefficient (simple method)
        # Handle both positive and negative timing offsets
        if timing_offset >= 0:
            # RX is delayed relative to TX
            if timing_offset < len(tx):
                tx_aligned = tx[:len(tx)-timing_offset]
                rx_aligned = rx[timing_offset:]
                # Make sure they're the same length
                min_aligned = min(len(tx_aligned), len(rx_aligned))
                h = np.mean(rx_aligned[:min_aligned] / (tx_aligned[:min_aligned] + 1e-10))
            else:
                # Offset too large, use simple estimate
                h = np.mean(rx) / (np.mean(tx) + 1e-10)
        else:
            # TX is delayed relative to RX
            offset = abs(timing_offset)
            if offset < len(rx):
                tx_aligned = tx[offset:]
                rx_aligned = rx[:len(rx)-offset]
                # Make sure they're the same length
                min_aligned = min(len(tx_aligned), len(rx_aligned))
                h = np.mean(rx_aligned[:min_aligned] / (tx_aligned[:min_aligned] + 1e-10))
            else:
                # Offset too large, use simple estimate
                h = np.mean(rx) / (np.mean(tx) + 1e-10)
        
        print(f"\nChannel Estimation:")
        print(f"  Timing Offset: {timing_offset} samples ({timing_offset/self.fs*1e6:.2f} μs)")
        print(f"  Channel Gain: {np.abs(h):.4f} ({20*np.log10(np.abs(h)):.2f} dB)")
        print(f"  Channel Phase: {np.angle(h, deg=True):.2f}°")
        print(f"  Path Loss: {-20*np.log10(np.abs(h)):.2f} dB")
        
        return h, timing_offset
    
    def plot_comparison(self, tx_data, rx_data, title="TX vs RX Comparison"):
        """
        Plot TX and RX signals for comparison
        """
        samples = min(len(tx_data), len(rx_data), 1000)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Constellation diagrams
        axes[0, 0].scatter(tx_data[:samples].real, tx_data[:samples].imag, 
                          alpha=0.5, s=1, label='TX')
        axes[0, 0].set_xlabel('I')
        axes[0, 0].set_ylabel('Q')
        axes[0, 0].set_title('TX Constellation')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        axes[0, 0].axis('equal')
        
        axes[0, 1].scatter(rx_data[:samples].real, rx_data[:samples].imag, 
                          alpha=0.5, s=1, label='RX', color='red')
        axes[0, 1].set_xlabel('I')
        axes[0, 1].set_ylabel('Q')
        axes[0, 1].set_title('RX Constellation')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()
        axes[0, 1].axis('equal')
        
        # Magnitude comparison
        axes[1, 0].plot(np.abs(tx_data[:samples]), label='TX', linewidth=1)
        axes[1, 0].plot(np.abs(rx_data[:samples]), label='RX', linewidth=1, alpha=0.7)
        axes[1, 0].set_xlabel('Sample')
        axes[1, 0].set_ylabel('Magnitude')
        axes[1, 0].set_title('Magnitude Comparison')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend()
        
        # Phase comparison
        axes[1, 1].plot(np.angle(tx_data[:samples], deg=True), label='TX', linewidth=1)
        axes[1, 1].plot(np.angle(rx_data[:samples], deg=True), label='RX', linewidth=1, alpha=0.7)
        axes[1, 1].set_xlabel('Sample')
        axes[1, 1].set_ylabel('Phase (degrees)')
        axes[1, 1].set_title('Phase Comparison')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()
        
        plt.suptitle(title, fontsize=14, fontweight='bold', y=1.00)
        plt.tight_layout()
        return fig
    
    def plot_channel_frequency_response(self, tx_data, rx_data, title="Channel Frequency Response"):
        """
        Plot channel frequency response
        """
        min_len = min(len(tx_data), len(rx_data))
        
        # Compute FFTs
        TX = np.fft.fftshift(np.fft.fft(tx_data[:min_len]))
        RX = np.fft.fftshift(np.fft.fft(rx_data[:min_len]))
        
        # Channel frequency response
        H = RX / (TX + 1e-10)
        
        # Frequency axis
        freq = np.fft.fftshift(np.fft.fftfreq(min_len, 1/self.fs))
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Magnitude
        ax1.plot(freq/1e6, 20*np.log10(np.abs(H) + 1e-10))
        ax1.set_ylabel('Magnitude (dB)', fontsize=11)
        ax1.set_title(f'{title} - Magnitude', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Phase
        ax2.plot(freq/1e6, np.angle(H, deg=True))
        ax2.set_xlabel('Frequency (MHz)', fontsize=11)
        ax2.set_ylabel('Phase (degrees)', fontsize=11)
        ax2.set_title(f'{title} - Phase', fontsize=13, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig

# ============================================================
# MAIN SCRIPT WITH CORRECT FILE PATHS
# ============================================================

if __name__ == "__main__":
    # Initialize analyzer
    analyzer = MIMOBeamformingAnalysis(sample_rate=5e6, center_freq=2.4e9)
    
    print("="*60)
    print("MIMO BEAMFORMING ANALYSIS - BladeRF/AD9361")
    print("="*60)
    
    # Print current directory
    print(f"\nCurrent working directory: {os.getcwd()}")
    
    # IMPORTANT: Update these paths to match your file locations!
    # Option 1: Use full paths
    base_path = "/home/mau/mimo_bayesian/CSV_conversion/"
    
    # Option 2: Or use relative paths if running from the correct directory
    # base_path = ""  # Empty string if files are in current directory
    
    passive_file = os.path.join(base_path, "passivetest_rx only1.csv")
    tx_file = os.path.join(base_path, "txrx1_tx_Sam.csv")
    rx_file = os.path.join(base_path, "txrx1_rx_Sam.csv")
    
    print(f"\nLooking for files:")
    print(f"  1. {passive_file}")
    print(f"  2. {tx_file}")
    print(f"  3. {rx_file}")
    
    # Check if files exist
    for file in [passive_file, tx_file, rx_file]:
        if os.path.exists(file):
            print(f"  ✓ Found: {os.path.basename(file)}")
        else:
            print(f"  ✗ Missing: {file}")
    
    # Load data
    print("\n1. Loading data...")
    passive_rx = analyzer.parse_complex_csv(passive_file)
    tx_signal = analyzer.parse_complex_csv(tx_file)
    rx_signal = analyzer.parse_complex_csv(rx_file)
    
    # Check if data loaded successfully
    if passive_rx is None or tx_signal is None or rx_signal is None:
        print("\nERROR: Could not load all data files. Please check file paths!")
        print("\nTo fix this:")
        print("1. Update the 'base_path' variable in the script to match your directory")
        print("2. Or run the script from the directory containing your CSV files")
        print("3. Or provide full paths to the files")
        exit(1)
    
    print(f"  ✓ Loaded passive_rx: {len(passive_rx)} samples")
    print(f"  ✓ Loaded tx_signal: {len(tx_signal)} samples")
    print(f"  ✓ Loaded rx_signal: {len(rx_signal)} samples")
    
    # Preprocess signals
    print("\n2. Preprocessing signals...")
    tx_clean = analyzer.preprocess_signal(tx_signal, remove_dc=True, normalize=True)
    rx_clean = analyzer.preprocess_signal(rx_signal, remove_dc=True, normalize=False)
    
    # SNR Estimation
    print("\n3. Estimating SNR...")
    snr = analyzer.estimate_snr(rx_clean, passive_rx)
    
    # Channel Estimation
    print("\n4. Estimating channel...")
    h, timing_offset = analyzer.estimate_channel(tx_clean, rx_clean)
    
    # Generate visualizations
    print("\n5. Generating thesis-ready visualizations...")
    
    # Create output directory
    output_dir = "thesis_figures"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"  Created output directory: {output_dir}")
    
    # Comparison plot
    fig1 = analyzer.plot_comparison(tx_clean, rx_clean, 
                                    "TX/RX Signal Comparison - MIMO System")
    fig1.savefig(os.path.join(output_dir, 'thesis_tx_rx_comparison.png'), 
                 dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: thesis_tx_rx_comparison.png")
    
    # Channel frequency response
    fig2 = analyzer.plot_channel_frequency_response(tx_clean, rx_clean,
                                                    "Measured Channel Response")
    fig2.savefig(os.path.join(output_dir, 'thesis_channel_response.png'), 
                 dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: thesis_channel_response.png")
    
    print("\n" + "="*60)
    print("Analysis complete! Files saved in:", output_dir)
    print("="*60)
    
    # Show plots
    plt.show()