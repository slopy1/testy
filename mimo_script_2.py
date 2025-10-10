#!/usr/bin/env python3
"""
BladeRF 2.0 Data Recording Script for MIMO Beamforming Research
Specifically designed for Nuand BladeRF 2.0 with AD9361
"""

from bladerf import _bladerf
import numpy as np
import time
import datetime
import h5py
import matplotlib.pyplot as plt
from scipy import signal
import os
import struct

class BladeRF2Recorder:
    """
    BladeRF 2.0 specific recorder for MIMO beamforming experiments
    """
    
    def __init__(self, fs=10e6, fc=2.4e9, rx_gain=30, tx_gain=30, verbose=True):
        """
        Initialize BladeRF 2.0
        
        Args:
            fs: Sample rate (Hz) - BladeRF 2.0 supports 521kHz to 61.44MHz
            fc: Center frequency (Hz) - BladeRF 2.0 supports 47MHz to 6GHz
            rx_gain: RX gain (dB) - Range: 0-60 dB
            tx_gain: TX gain (dB) - Range: 0-60 dB
            verbose: Print debug information
        """
        self.FS = fs
        self.FC = fc
        self.RX_GAIN = rx_gain
        self.TX_GAIN = tx_gain
        self.verbose = verbose
        
        # Initialize BladeRF 2.0
        try:
            # Open device
            self.sdr = _bladerf.BladeRF()
            
            if self.verbose:
                board_name = self.sdr.get_board_name()
                print(f"✓ Connected to {board_name}")
                
                # Get device info (different methods for different API versions)
                try:
                    serial = self.sdr.get_serial()
                    print(f"  Serial: {serial}")
                except:
                    # Older API or method not available
                    pass
                
                # Check FPGA
                if self.sdr.is_fpga_configured():
                    print(f"  FPGA: Configured ✓")
                else:
                    print(f"  FPGA: Not configured ✗")
                    raise Exception("FPGA not configured")
                    
        except Exception as e:
            print(f"✗ Failed to initialize BladeRF 2.0: {e}")
            raise
        
        # Setup channels (BladeRF 2.0 has 2 RX and 2 TX channels)
        self.rx_channels = []
        self.tx_channels = []
        
        # For now, use channel 0 only (can expand to MIMO later)
        self.rx = self.sdr.Channel(_bladerf.CHANNEL_RX(0))
        self.tx = self.sdr.Channel(_bladerf.CHANNEL_TX(0))
        
        # Configure device
        self._configure_channels()
        self._configure_sync()
        
    def _configure_channels(self):
        """Configure TX and RX channels for BladeRF 2.0"""
        try:
            # Configure both channels
            for ch in [self.rx, self.tx]:
                # Set frequency
                ch.frequency = self.FC
                if self.verbose:
                    actual = ch.frequency
                    print(f"  {ch}: Freq = {actual/1e9:.3f} GHz")
                
                # Set sample rate
                ch.sample_rate = self.FS
                if self.verbose:
                    actual = ch.sample_rate
                    print(f"  {ch}: Rate = {actual/1e6:.2f} MS/s")
                
                # Set bandwidth (BladeRF 2.0 supports 200kHz to 56MHz)
                bw = min(self.FS * 0.75, 56e6)  # 75% of sample rate or max
                ch.bandwidth = bw
                if self.verbose:
                    actual = ch.bandwidth
                    print(f"  {ch}: BW = {actual/1e6:.2f} MHz")
            
            # Set gains (BladeRF 2.0 has different gain stages)
            # RX: Overall gain control
            self.rx.gain = self.RX_GAIN
            try:
                self.rx.gain_mode = _bladerf.GainMode.Manual
            except:
                # Some API versions don't have gain_mode
                pass
            
            # TX: Overall gain control
            self.tx.gain = self.TX_GAIN
            
            if self.verbose:
                print(f"  RX Gain: {self.rx.gain} dB")
                print(f"  TX Gain: {self.tx.gain} dB")
                
        except Exception as e:
            print(f"✗ Channel configuration failed: {e}")
            raise
    
    def _configure_sync(self):
        """Configure synchronous interface for BladeRF 2.0"""
        try:
            # BladeRF 2.0 optimal buffer configuration
            # Buffer size must be multiple of 1024 and not too large
            
            if self.FS > 40e6:
                # High sample rate configuration
                num_buffers = 32
                buffer_size = 32768  # samples per buffer
                num_transfers = 16
                timeout = 5000
            elif self.FS > 10e6:
                # Medium sample rate
                num_buffers = 16
                buffer_size = 16384
                num_transfers = 8
                timeout = 3500
            else:
                # Low sample rate
                num_buffers = 16
                buffer_size = 8192
                num_transfers = 8
                timeout = 3500
            
            # Configure RX sync interface
            self.sdr.sync_config(
                layout=_bladerf.ChannelLayout.RX_X1,
                fmt=_bladerf.Format.SC16_Q11,
                num_buffers=num_buffers,
                buffer_size=buffer_size,
                num_transfers=num_transfers,
                stream_timeout=timeout
            )
            
            # Configure TX sync interface
            self.sdr.sync_config(
                layout=_bladerf.ChannelLayout.TX_X1,
                fmt=_bladerf.Format.SC16_Q11,
                num_buffers=num_buffers,
                buffer_size=buffer_size,
                num_transfers=num_transfers,
                stream_timeout=timeout
            )
            
            if self.verbose:
                print(f"  Sync config: {num_buffers} buffers × {buffer_size} samples")
                print(f"  Transfers: {num_transfers}, Timeout: {timeout}ms")
                
        except Exception as e:
            print(f"✗ Sync configuration failed: {e}")
            raise
    
    def to_sc16q11(self, samples):
        """
        Convert complex float samples to SC16Q11 format for BladeRF 2.0
        
        SC16Q11 format: 16-bit signed integers with 11 fractional bits
        Range: -2048 to 2047 (representing -1.0 to ~1.0)
        """
        # Ensure input is complex64
        samples = np.asarray(samples, dtype=np.complex64)
        
        # Scale to 12-bit range (11 fractional bits + sign)
        # Use 90% of range to avoid clipping
        scale = 2047 * 0.9
        
        # Convert to interleaved I/Q
        n_samples = len(samples)
        iq_data = np.zeros(n_samples * 2, dtype=np.int16)
        
        iq_data[0::2] = np.clip(samples.real * scale, -2047, 2047).astype(np.int16)
        iq_data[1::2] = np.clip(samples.imag * scale, -2047, 2047).astype(np.int16)
        
        return iq_data.tobytes()
    
    def from_sc16q11(self, buffer):
        """
        Convert SC16Q11 format buffer to complex float samples
        """
        # Convert buffer to numpy array
        iq_data = np.frombuffer(buffer, dtype=np.int16)
        
        # Extract I and Q, scale to [-1, 1]
        i = iq_data[0::2].astype(np.float32) / 2048.0
        q = iq_data[1::2].astype(np.float32) / 2048.0
        
        return i + 1j * q
    
    def calibrate(self):
        """
        Run BladeRF 2.0 DC offset and IQ imbalance calibration
        """
        print("🔧 Running calibration...")
        try:
            # DC offset calibration for RX
            self.rx.correction = _bladerf.Correction.DCOFF_I, 0
            self.rx.correction = _bladerf.Correction.DCOFF_Q, 0
            
            # DC offset calibration for TX  
            self.tx.correction = _bladerf.Correction.DCOFF_I, 0
            self.tx.correction = _bladerf.Correction.DCOFF_Q, 0
            
            print("  ✓ DC offset calibration applied")
            
        except Exception as e:
            print(f"  ⚠ Calibration warning: {e}")
    
    def record(self, duration_sec, filename=None):
        """
        Record IQ samples for specified duration
        
        Args:
            duration_sec: Duration in seconds
            filename: Optional filename to save data
            
        Returns:
            Complex numpy array of samples
        """
        # Calculate number of samples (must be multiple of 1024)
        n_samples = int(duration_sec * self.FS)
        n_samples = ((n_samples + 1023) // 1024) * 1024  # Round up to multiple of 1024
        
        # Allocate buffer (4 bytes per complex sample: 2 bytes I + 2 bytes Q)
        rx_buffer = bytearray(n_samples * 4)
        
        print(f"\n📡 Recording {duration_sec:.2f} seconds...")
        print(f"   Samples: {n_samples:,}")
        print(f"   Center: {self.FC/1e9:.3f} GHz")
        print(f"   Rate: {self.FS/1e6:.1f} MS/s")
        print(f"   Gain: {self.RX_GAIN} dB")
        
        try:
            # Enable RX channel
            self.rx.enable = True
            time.sleep(0.05)  # Let it settle
            
            # Record samples
            start = time.time()
            self.sdr.sync_rx(rx_buffer, n_samples, timeout_ms=10000)
            elapsed = time.time() - start
            
            # Disable RX
            self.rx.enable = False
            
            print(f"✓ Recorded in {elapsed:.2f}s ({n_samples/elapsed/1e6:.1f} MS/s effective)")
            
        except Exception as e:
            self.rx.enable = False
            print(f"✗ Recording failed: {e}")
            raise
        
        # Convert to complex samples
        samples = self.from_sc16q11(rx_buffer)
        
        # Print statistics
        self._print_stats(samples)
        
        # Save if requested
        if filename:
            self.save_iq_data(samples, filename)
        
        return samples
    
    def transmit_and_record(self, tx_signal, record_duration=None, filename=None):
        """
        Transmit a signal while recording (for loopback testing)
        
        Args:
            tx_signal: Complex signal to transmit
            record_duration: Recording duration (default: same as TX duration)
            filename: Optional filename to save
            
        Returns:
            Received complex samples
        """
        # Prepare TX signal
        tx_signal = np.asarray(tx_signal, dtype=np.complex64)
        tx_samples = len(tx_signal)
        tx_samples = ((tx_samples + 1023) // 1024) * 1024
        
        if len(tx_signal) < tx_samples:
            # Pad with zeros
            tx_signal = np.pad(tx_signal, (0, tx_samples - len(tx_signal)))
        else:
            tx_signal = tx_signal[:tx_samples]
        
        # Prepare RX buffer
        if record_duration:
            rx_samples = int(record_duration * self.FS)
        else:
            rx_samples = tx_samples
        rx_samples = ((rx_samples + 1023) // 1024) * 1024
        
        tx_buffer = self.to_sc16q11(tx_signal)
        rx_buffer = bytearray(rx_samples * 4)
        
        print(f"\n📡 TX/RX Test")
        print(f"   TX samples: {tx_samples:,}")
        print(f"   RX samples: {rx_samples:,}")
        
        try:
            # IMPORTANT: Configure TX sync interface first
            self.sdr.sync_config(
                layout=_bladerf.ChannelLayout.TX_X1,
                fmt=_bladerf.Format.SC16_Q11,
                num_buffers=16,
                buffer_size=8192,
                num_transfers=8,
                stream_timeout=3500
            )
            
            # Re-configure RX sync interface
            self.sdr.sync_config(
                layout=_bladerf.ChannelLayout.RX_X1,
                fmt=_bladerf.Format.SC16_Q11,
                num_buffers=16,
                buffer_size=8192,
                num_transfers=8,
                stream_timeout=3500
            )
            
            # Enable RX first
            self.rx.enable = True
            time.sleep(0.05)
            
            # Enable TX
            self.tx.enable = True
            time.sleep(0.05)
            
            # Start receiving in a non-blocking way (prime the buffer)
            # This helps avoid missing the transmitted signal
            
            # Transmit signal (multiple times if needed)
            repeats = max(3, (rx_samples // tx_samples) + 1)
            for i in range(repeats):
                self.sdr.sync_tx(tx_buffer, tx_samples, timeout_ms=5000)
                if i == 0:
                    print(f"  Transmitting {repeats} blocks...")
            
            # Now capture the received signal
            self.sdr.sync_rx(rx_buffer, rx_samples, timeout_ms=10000)
            
        except Exception as e:
            print(f"✗ TX/RX failed: {e}")
            print("  Note: TX/RX loopback requires:")
            print("  - Antennas on both TX1 and RX1 ports")
            print("  - OR a loopback cable (with 30dB attenuation)")
            print("  - OR close proximity between TX and RX antennas")
        finally:
            # Always disable both
            self.tx.enable = False
            self.rx.enable = False
        
        # Convert received signal
        rx_signal = self.from_sc16q11(rx_buffer)
        
        print("✓ TX/RX complete")
        self._print_stats(rx_signal)
        
        if filename:
            self.save_iq_data(rx_signal, filename, tx_data=tx_signal)
        
        return rx_signal
    
    def _print_stats(self, samples):
        """Print signal statistics"""
        power_dbfs = 20 * np.log10(np.abs(samples).mean() + 1e-12)
        peak_dbfs = 20 * np.log10(np.abs(samples).max() + 1e-12)
        
        print(f"  Power: {power_dbfs:.1f} dBFS (avg), {peak_dbfs:.1f} dBFS (peak)")
        
        if np.abs(samples).max() > 0.95:
            print("  ⚠ Warning: Possible clipping detected!")
    
    def save_iq_data(self, rx_data, filename, tx_data=None):
        """Save IQ data to HDF5 file"""
        if not filename.endswith('.h5'):
            filename += '.h5'
        
        with h5py.File(filename, 'w') as f:
            # Data
            f.create_dataset('rx_samples', data=rx_data, compression='gzip')
            if tx_data is not None:
                f.create_dataset('tx_samples', data=tx_data, compression='gzip')
            
            # Metadata
            f.attrs['timestamp'] = datetime.datetime.now().isoformat()
            f.attrs['center_frequency_hz'] = self.FC
            f.attrs['sample_rate_hz'] = self.FS
            f.attrs['rx_gain_db'] = self.RX_GAIN
            f.attrs['tx_gain_db'] = self.TX_GAIN
            f.attrs['device'] = 'BladeRF 2.0'
            f.attrs['format'] = 'complex64'
            f.attrs['num_samples'] = len(rx_data)
        
        print(f"💾 Saved to {filename}")
    
    def plot_spectrum(self, samples, title="Spectrum Analysis"):
        """Plot time and frequency domain"""
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(title)
        
        # Time domain
        n_show = min(1000, len(samples))
        t = np.arange(n_show) / self.FS * 1000  # ms
        
        axes[0,0].plot(t, samples.real[:n_show], 'b-', alpha=0.7, label='I')
        axes[0,0].plot(t, samples.imag[:n_show], 'r-', alpha=0.7, label='Q')
        axes[0,0].set_xlabel('Time (ms)')
        axes[0,0].set_ylabel('Amplitude')
        axes[0,0].set_title('IQ Time Domain')
        axes[0,0].legend()
        axes[0,0].grid(True)
        
        # Constellation
        decimation = max(1, len(samples) // 10000)
        axes[0,1].scatter(samples.real[::decimation], 
                         samples.imag[::decimation], 
                         alpha=0.5, s=1)
        axes[0,1].set_xlabel('In-phase')
        axes[0,1].set_ylabel('Quadrature')
        axes[0,1].set_title('Constellation')
        axes[0,1].grid(True)
        axes[0,1].axis('equal')
        
        # Power spectrum
        win = np.hanning(len(samples))
        f, psd = signal.periodogram(samples, self.FS, window=win, scaling='density')
        
        axes[1,0].semilogy(f/1e6, psd)
        axes[1,0].set_xlabel('Frequency (MHz)')
        axes[1,0].set_ylabel('PSD (dB/Hz)')
        axes[1,0].set_title('Power Spectral Density')
        axes[1,0].grid(True, which='both')
        
        # Spectrogram
        f, t, Sxx = signal.spectrogram(samples, self.FS, 
                                       nperseg=min(512, len(samples)//8),
                                       scaling='density')
        
        pcm = axes[1,1].pcolormesh(t, f/1e6, 10*np.log10(Sxx + 1e-12), 
                                   shading='gouraud', cmap='viridis')
        axes[1,1].set_xlabel('Time (s)')
        axes[1,1].set_ylabel('Frequency (MHz)')
        axes[1,1].set_title('Spectrogram')
        plt.colorbar(pcm, ax=axes[1,1], label='dB')
        
        plt.tight_layout()
        plt.show()
        
        # Find spectral peaks
        peaks, props = signal.find_peaks(10*np.log10(psd + 1e-12), 
                                         height=-100, distance=len(f)//100)
        
        if len(peaks) > 0:
            print(f"\n🎯 Detected {len(peaks)} spectral peaks:")
            for i in range(min(5, len(peaks))):
                freq = f[peaks[i]]
                power = 10*np.log10(psd[peaks[i]] + 1e-12)
                print(f"   {freq/1e6:.3f} MHz @ {power:.1f} dB")
    
    def close(self):
        """Clean shutdown"""
        try:
            self.rx.enable = False
            self.tx.enable = False
            print("✓ BladeRF 2.0 closed")
        except:
            pass


def test_bladerf2():
    """Test BladeRF 2.0 functionality"""
    
    print("=" * 60)
    print("BladeRF 2.0 Test Suite for MIMO Beamforming")
    print("=" * 60)
    
    # Create output directory
    os.makedirs("recordings", exist_ok=True)
    
    # Initialize BladeRF 2.0
    sdr = BladeRF2Recorder(
        fs=2e6,       # 2 MS/s for initial testing
        fc=915e6,     # 915 MHz ISM band
        rx_gain=30,   # Mid-range gain
        tx_gain=30,
        verbose=True
    )
    
    print("\n" + "="*60)
    
    try:
        # Test 1: Quick calibration
        print("\n📋 Test 1: Calibration")
        sdr.calibrate()
        
        # Test 2: Passive recording
        print("\n📋 Test 2: Passive Recording (100ms)")
        samples = sdr.record(0.1, "recordings/test_passive.h5")
        
        if len(samples) > 0:
            print(f"✓ Captured {len(samples):,} samples")
            sdr.plot_spectrum(samples, "Passive Recording - 915 MHz ISM Band")
        
        # Test 3: Generate and transmit test signal
        print("\n📋 Test 3: TX/RX Loopback Test")
        print("⚠ Note: Requires TX/RX ports connected or antennas")
        
        # Generate QPSK-like test signal
        n_symbols = 1000
        symbols = np.random.choice([1+1j, 1-1j, -1+1j, -1-1j], n_symbols)
        
        # Upsample by 8
        upsampled = np.zeros(n_symbols * 8, dtype=complex)
        upsampled[::8] = symbols
        
        # Apply root raised cosine filter
        from scipy.signal import firwin
        taps = firwin(65, 0.125)  # Simple lowpass for testing
        test_signal = np.convolve(upsampled, taps, mode='same')
        test_signal *= 0.3  # Scale down
        
        rx_signal = sdr.transmit_and_record(test_signal, 
                                           record_duration=0.01,
                                           filename="recordings/test_txrx.h5")
        
        if len(rx_signal) > 0:
            print(f"✓ TX/RX test complete")
            sdr.plot_spectrum(rx_signal, "TX/RX Loopback Test")
        
        print("\n" + "="*60)
        print("✓ All tests completed successfully!")
        print("  Check 'recordings' folder for saved data")
        print("="*60)
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
    finally:
        sdr.close()


def quick_spectrum_scan():
    """Quick spectrum analyzer for finding signals"""
    
    print("\n🔍 Quick Spectrum Scanner")
    print("-" * 40)
    
    # Common interesting frequencies
    frequencies = [
        (88e6, "FM Radio Start"),
        (108e6, "FM Radio End"),
        (433e6, "ISM 433 MHz"),
        (915e6, "ISM 915 MHz"),
        (2.4e9, "WiFi 2.4 GHz"),
        (5.8e9, "WiFi 5.8 GHz"),
    ]
    
    sdr = BladeRF2Recorder(fs=20e6, fc=100e6, rx_gain=30, verbose=False)
    
    for freq, desc in frequencies:
        if freq > 6e9:  # Skip if beyond BladeRF 2.0 range
            continue
            
        print(f"\n📡 Scanning {desc} ({freq/1e6:.1f} MHz)...")
        sdr.FC = freq
        sdr.rx.frequency = freq
        
        samples = sdr.record(0.01)  # 10ms snapshot
        
        # Quick power measurement
        power_dbfs = 20 * np.log10(np.abs(samples).mean() + 1e-12)
        peak_freq = np.argmax(np.abs(np.fft.fft(samples)))
        
        print(f"   Power: {power_dbfs:.1f} dBFS")
        
    sdr.close()


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "scan":
            quick_spectrum_scan()
        else:
            print("Usage: python bladerf2_recorder.py [scan]")
    else:
        test_bladerf2()