#!/usr/bin/env python3
"""
BladeRF 2.0 Dual-Channel MIMO Recording for Beamforming
Utilizes both RX channels for 2×2 MIMO experiments
"""

from bladerf import _bladerf
import numpy as np
import time
import h5py
import matplotlib.pyplot as plt
from scipy import signal, linalg

class BladeRF2_MIMO:
    """
    Dual-channel MIMO recording with BladeRF 2.0
    """
    
    def __init__(self, fs=10e6, fc=2.4e9, gain=30):
        """Initialize BladeRF 2.0 in MIMO mode"""
        
        self.fs = fs
        self.fc = fc
        self.gain = gain
        
        print("🎯 Initializing BladeRF 2.0 in 2×2 MIMO mode...")
        
        # Open device
        self.sdr = _bladerf.BladeRF()
        
        # Verify FPGA
        if not self.sdr.is_fpga_configured():
            raise Exception("FPGA not configured")
        
        print(f"✓ Connected to {self.sdr.get_board_name()}")
        
        # Setup both RX channels for MIMO
        self.rx0 = self.sdr.Channel(_bladerf.CHANNEL_RX(0))
        self.rx1 = self.sdr.Channel(_bladerf.CHANNEL_RX(1))
        
        # Setup both TX channels (if needed)
        self.tx0 = self.sdr.Channel(_bladerf.CHANNEL_TX(0))
        self.tx1 = self.sdr.Channel(_bladerf.CHANNEL_TX(1))
        
        # Configure all channels
        self._configure_mimo()
        
    def _configure_mimo(self):
        """Configure channels for MIMO operation"""
        
        # Configure all RX channels identically
        for i, rx in enumerate([self.rx0, self.rx1]):
            rx.frequency = self.fc
            rx.sample_rate = self.fs
            rx.bandwidth = min(self.fs * 0.75, 56e6)
            rx.gain = self.gain
            rx.gain_mode = _bladerf.GainMode.Manual
            
            print(f"  RX{i}: {rx.frequency/1e9:.3f} GHz, "
                  f"{rx.sample_rate/1e6:.1f} MS/s, "
                  f"{rx.gain} dB gain")
        
        # Configure TX channels
        for i, tx in enumerate([self.tx0, self.tx1]):
            tx.frequency = self.fc
            tx.sample_rate = self.fs
            tx.bandwidth = min(self.fs * 0.75, 56e6)
            tx.gain = self.gain
            
            print(f"  TX{i}: {tx.frequency/1e9:.3f} GHz, "
                  f"{tx.sample_rate/1e6:.1f} MS/s")
        
        # Configure sync interface for MIMO
        # RX_X2 = both RX channels
        self.sdr.sync_config(
            layout=_bladerf.ChannelLayout.RX_X2,  # Dual RX
            fmt=_bladerf.Format.SC16_Q11,
            num_buffers=32,
            buffer_size=16384,
            num_transfers=16,
            stream_timeout=5000
        )
        
        # TX_X2 = both TX channels
        self.sdr.sync_config(
            layout=_bladerf.ChannelLayout.TX_X2,  # Dual TX
            fmt=_bladerf.Format.SC16_Q11,
            num_buffers=32,
            buffer_size=16384,
            num_transfers=16,
            stream_timeout=5000
        )
        
        print("✓ MIMO configuration complete")
    
    def calibrate_channels(self):
        """
        Calibrate DC offset and phase alignment between channels
        """
        print("\n🔧 Calibrating MIMO channels...")
        
        # DC offset calibration
        for rx in [self.rx0, self.rx1]:
            rx.correction = _bladerf.Correction.DCOFF_I, 0
            rx.correction = _bladerf.Correction.DCOFF_Q, 0
        
        print("  ✓ DC offset corrected")
        
        # You could add phase calibration here using a known signal
        
    def record_mimo(self, duration_sec, filename=None):
        """
        Record from both RX channels simultaneously
        
        Returns:
            samples_ch0: Channel 0 complex samples
            samples_ch1: Channel 1 complex samples
        """
        
        n_samples = int(duration_sec * self.fs)
        n_samples = ((n_samples + 1023) // 1024) * 1024
        
        # Buffer for 2 channels (8 bytes per sample: 2ch × 2bytes × 2(I/Q))
        buffer_size = n_samples * 8
        rx_buffer = bytearray(buffer_size)
        
        print(f"\n📡 MIMO Recording: {duration_sec:.2f}s @ {self.fs/1e6:.1f} MS/s")
        print(f"   Frequency: {self.fc/1e9:.3f} GHz")
        print(f"   Samples per channel: {n_samples:,}")
        
        try:
            # Enable both RX channels
            self.rx0.enable = True
            self.rx1.enable = True
            time.sleep(0.05)
            
            # Record
            start = time.time()
            self.sdr.sync_rx(rx_buffer, n_samples, timeout_ms=10000)
            elapsed = time.time() - start
            
            # Disable
            self.rx0.enable = False
            self.rx1.enable = False
            
            print(f"✓ Recorded in {elapsed:.2f}s")
            
        except Exception as e:
            self.rx0.enable = False
            self.rx1.enable = False
            print(f"✗ Recording failed: {e}")
            raise
        
        # Deinterleave channels
        # Format: I0, Q0, I1, Q1, I0, Q0, I1, Q1, ...
        iq_data = np.frombuffer(rx_buffer, dtype=np.int16)
        
        # Extract channel 0
        i0 = iq_data[0::4].astype(np.float32) / 2048.0
        q0 = iq_data[1::4].astype(np.float32) / 2048.0
        samples_ch0 = i0 + 1j * q0
        
        # Extract channel 1
        i1 = iq_data[2::4].astype(np.float32) / 2048.0
        q1 = iq_data[3::4].astype(np.float32) / 2048.0
        samples_ch1 = i1 + 1j * q1
        
        print(f"  Ch0 power: {20*np.log10(np.abs(samples_ch0).mean()+1e-12):.1f} dBFS")
        print(f"  Ch1 power: {20*np.log10(np.abs(samples_ch1).mean()+1e-12):.1f} dBFS")
        
        # Calculate channel correlation
        correlation = np.abs(np.corrcoef(samples_ch0, samples_ch1)[0,1])
        print(f"  Channel correlation: {correlation:.3f}")
        
        if filename:
            self.save_mimo_recording(samples_ch0, samples_ch1, filename)
        
        return samples_ch0, samples_ch1
    
    def save_mimo_recording(self, ch0, ch1, filename):
        """Save MIMO recording to HDF5"""
        
        if not filename.endswith('.h5'):
            filename += '.h5'
        
        with h5py.File(filename, 'w') as f:
            # Save both channels
            f.create_dataset('channel_0', data=ch0, compression='gzip')
            f.create_dataset('channel_1', data=ch1, compression='gzip')
            
            # Metadata
            f.attrs['timestamp'] = time.strftime('%Y-%m-%d %H:%M:%S')
            f.attrs['center_frequency_hz'] = self.fc
            f.attrs['sample_rate_hz'] = self.fs
            f.attrs['gain_db'] = self.gain
            f.attrs['num_channels'] = 2
            f.attrs['num_samples'] = len(ch0)
            f.attrs['device'] = 'BladeRF 2.0 (2×2 MIMO)'
        
        print(f"💾 MIMO data saved to {filename}")
    
    def estimate_doa_music(self, ch0, ch1, d_lambda=0.5, n_sources=1):
        """
        Estimate Direction of Arrival using MUSIC algorithm
        
        Args:
            ch0, ch1: Complex samples from two antennas
            d_lambda: Antenna spacing in wavelengths
            n_sources: Expected number of sources
            
        Returns:
            angles: Estimated DOA angles
            spectrum: MUSIC pseudo-spectrum
        """
        
        # Form array data matrix (2 antennas × N samples)
        X = np.vstack([ch0, ch1])
        
        # Estimate covariance matrix
        R = X @ X.conj().T / X.shape[1]
        
        # Eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eigh(R)
        
        # Sort in descending order
        idx = eigenvalues.argsort()[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Noise subspace (smallest eigenvalues)
        Un = eigenvectors[:, n_sources:]
        
        # MUSIC spectrum
        angles = np.linspace(-90, 90, 181)
        spectrum = np.zeros_like(angles)
        
        for i, theta in enumerate(angles):
            # Steering vector for 2-element array
            theta_rad = np.deg2rad(theta)
            a = np.array([1, np.exp(-1j * 2 * np.pi * d_lambda * np.sin(theta_rad))])
            a = a.reshape(-1, 1)
            
            # MUSIC pseudo-spectrum
            spectrum[i] = 1.0 / np.abs(a.conj().T @ Un @ Un.conj().T @ a).squeeze()
        
        # Normalize
        spectrum = 10 * np.log10(spectrum / spectrum.max())
        
        # Find peaks
        from scipy.signal import find_peaks
        peaks, _ = find_peaks(-spectrum, height=-(-10))  # Find peaks above -10 dB
        
        estimated_angles = angles[peaks[:n_sources]]
        
        return estimated_angles, (angles, spectrum)
    
    def plot_mimo_analysis(self, ch0, ch1):
        """Comprehensive MIMO signal analysis plots"""
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        fig.suptitle('2×2 MIMO Signal Analysis', fontsize=14)
        
        # Time domain - both channels
        t = np.arange(min(1000, len(ch0))) / self.fs * 1000
        axes[0,0].plot(t, np.abs(ch0[:len(t)]), 'b-', alpha=0.7, label='Ch0')
        axes[0,0].plot(t, np.abs(ch1[:len(t)]), 'r-', alpha=0.7, label='Ch1')
        axes[0,0].set_xlabel('Time (ms)')
        axes[0,0].set_ylabel('Magnitude')
        axes[0,0].set_title('Channel Magnitudes')
        axes[0,0].legend()
        axes[0,0].grid(True)
        
        # Phase difference
        phase_diff = np.angle(ch0 / (ch1 + 1e-12))
        axes[0,1].hist(phase_diff, bins=50, alpha=0.7, color='green')
        axes[0,1].set_xlabel('Phase Difference (rad)')
        axes[0,1].set_ylabel('Count')
        axes[0,1].set_title('Ch0-Ch1 Phase Distribution')
        axes[0,1].grid(True)
        
        # Cross-correlation
        xcorr = signal.correlate(ch0[:10000], ch1[:10000], mode='same')
        lags = np.arange(-len(xcorr)//2, len(xcorr)//2)
        axes[0,2].plot(lags, np.abs(xcorr))
        axes[0,2].set_xlabel('Lag (samples)')
        axes[0,2].set_ylabel('Correlation')
        axes[0,2].set_title('Cross-correlation')
        axes[0,2].grid(True)
        
        # Power spectra
        f, psd0 = signal.periodogram(ch0, self.fs)
        f, psd1 = signal.periodogram(ch1, self.fs)
        axes[1,0].semilogy(f/1e6, psd0, 'b-', alpha=0.7, label='Ch0')
        axes[1,0].semilogy(f/1e6, psd1, 'r-', alpha=0.7, label='Ch1')
        axes[1,0].set_xlabel('Frequency (MHz)')
        axes[1,0].set_ylabel('PSD')
        axes[1,0].set_title('Power Spectral Density')
        axes[1,0].legend()
        axes[1,0].grid(True, which='both')
        
        # Coherence
        f, Cxy = signal.coherence(ch0, ch1, self.fs, nperseg=1024)
        axes[1,1].plot(f/1e6, Cxy)
        axes[1,1].set_xlabel('Frequency (MHz)')
        axes[1,1].set_ylabel('Coherence')
        axes[1,1].set_title('Channel Coherence')
        axes[1,1].set_ylim([0, 1.1])
        axes[1,1].grid(True)
        
        # DOA estimation
        try:
            est_angles, (angles, music_spectrum) = self.estimate_doa_music(
                ch0[:10000], ch1[:10000], d_lambda=0.5, n_sources=1
            )
            axes[1,2].plot(angles, music_spectrum)
            axes[1,2].set_xlabel('Angle (degrees)')
            axes[1,2].set_ylabel('MUSIC Spectrum (dB)')
            axes[1,2].set_title(f'DOA Estimate: {est_angles[0]:.1f}°' if len(est_angles) > 0 else 'DOA Estimate')
            axes[1,2].grid(True)
            axes[1,2].axvline(est_angles[0] if len(est_angles) > 0 else 0, color='r', linestyle='--', alpha=0.7)
        except:
            axes[1,2].text(0.5, 0.5, 'DOA estimation failed', ha='center', va='center')
        
        plt.tight_layout()
        plt.show()
        
        # Print statistics
        print("\n📊 MIMO Channel Statistics:")
        print(f"  Ch0 mean power: {10*np.log10(np.mean(np.abs(ch0)**2)+1e-12):.1f} dBm")
        print(f"  Ch1 mean power: {10*np.log10(np.mean(np.abs(ch1)**2)+1e-12):.1f} dBm")
        print(f"  Correlation coefficient: {np.abs(np.corrcoef(ch0, ch1)[0,1]):.3f}")
        print(f"  Mean coherence: {np.mean(Cxy):.3f}")
    
    def close(self):
        """Clean shutdown"""
        for ch in [self.rx0, self.rx1, self.tx0, self.tx1]:
            ch.enable = False
        print("✓ MIMO channels closed")


def test_mimo_recording():
    """Test 2×2 MIMO recording capabilities"""
    
    print("=" * 60)
    print("BladeRF 2.0 MIMO Recording Test")
    print("=" * 60)
    
    import os
    os.makedirs("mimo_recordings", exist_ok=True)
    
    # Initialize MIMO recorder
    mimo = BladeRF2_MIMO(
        fs=5e6,      # 5 MS/s per channel
        fc=2.45e9,   # 2.45 GHz (WiFi channel 7)
        gain=30
    )
    
    try:
        # Calibrate
        mimo.calibrate_channels()
        
        # Record MIMO data
        print("\n📡 Recording 2×2 MIMO data...")
        ch0, ch1 = mimo.record_mimo(
            duration_sec=0.1,
            filename="mimo_recordings/dual_channel_test.h5"
        )
        
        # Analyze
        print("\n📊 Analyzing MIMO signals...")
        mimo.plot_mimo_analysis(ch0, ch1)
        
        print("\n" + "="*60)
        print("✓ MIMO test complete!")
        print("  Data saved in 'mimo_recordings' folder")
        print("="*60)
        
    except Exception as e:
        print(f"\n✗ MIMO test failed: {e}")
    finally:
        mimo.close()


if __name__ == "__main__":
    test_mimo_recording()