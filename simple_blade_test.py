#!/usr/bin/env python3
"""
Simple BladeRF 2.0 test script with minimal dependencies
Tests basic functionality step by step
"""

from bladerf import _bladerf
import numpy as np
import time

def simple_bladerf_test():
    """
    Test BladeRF 2.0 basic functionality with detailed error checking
    """
    
    print("=" * 60)
    print("BladeRF 2.0 Simple Functionality Test")
    print("=" * 60)
    
    # Step 1: Connect to device
    print("\n[Step 1] Connecting to BladeRF...")
    try:
        sdr = _bladerf.BladeRF()
        print("✓ Connected successfully")
    except Exception as e:
        print(f"✗ Failed to connect: {e}")
        return False
    
    # Step 2: Check device info
    print("\n[Step 2] Getting device information...")
    try:
        board = sdr.get_board_name()
        print(f"  Board: {board}")
        
        # Try different methods to get serial
        try:
            serial = sdr.get_serial()
            print(f"  Serial: {serial}")
        except:
            print("  Serial: (method not available)")
        
        # Check FPGA
        fpga_loaded = sdr.is_fpga_configured()
        print(f"  FPGA loaded: {fpga_loaded}")
        
        if not fpga_loaded:
            print("✗ FPGA not loaded! Please load FPGA first.")
            return False
            
    except Exception as e:
        print(f"✗ Failed to get device info: {e}")
        return False
    
    # Step 3: Configure RX channel
    print("\n[Step 3] Configuring RX channel 0...")
    try:
        rx = sdr.Channel(_bladerf.CHANNEL_RX(0))
        
        # Set frequency (100 MHz for testing)
        rx.frequency = 100e6
        print(f"  Frequency: {rx.frequency/1e6:.1f} MHz")
        
        # Set sample rate (2 MHz for testing)
        rx.sample_rate = 2e6
        print(f"  Sample rate: {rx.sample_rate/1e6:.1f} MS/s")
        
        # Set bandwidth
        rx.bandwidth = 1.5e6
        print(f"  Bandwidth: {rx.bandwidth/1e6:.1f} MHz")
        
        # Set gain
        rx.gain = 20
        print(f"  Gain: {rx.gain} dB")
        
        print("✓ RX channel configured")
        
    except Exception as e:
        print(f"✗ Failed to configure RX: {e}")
        return False
    
    # Step 4: Configure streaming
    print("\n[Step 4] Configuring streaming interface...")
    try:
        sdr.sync_config(
            layout=_bladerf.ChannelLayout.RX_X1,
            fmt=_bladerf.Format.SC16_Q11,
            num_buffers=16,
            buffer_size=8192,
            num_transfers=8,
            stream_timeout=3500
        )
        print("✓ Streaming configured")
        
    except Exception as e:
        print(f"✗ Failed to configure streaming: {e}")
        return False
    
    # Step 5: Try to receive samples
    print("\n[Step 5] Testing reception (100ms)...")
    try:
        # Number of samples (must be multiple of 1024)
        n_samples = int(0.1 * 2e6)  # 100ms at 2 MS/s
        n_samples = ((n_samples + 1023) // 1024) * 1024
        
        # Allocate buffer
        rx_buffer = bytearray(n_samples * 4)  # 4 bytes per complex sample
        
        # Enable RX
        rx.enable = True
        print("  RX enabled")
        time.sleep(0.05)  # Let it settle
        
        # Receive samples
        start = time.time()
        sdr.sync_rx(rx_buffer, n_samples, timeout_ms=5000)
        elapsed = time.time() - start
        
        # Disable RX
        rx.enable = False
        
        print(f"✓ Received {n_samples} samples in {elapsed:.3f} seconds")
        
        # Convert to complex samples
        iq_data = np.frombuffer(rx_buffer, dtype=np.int16)
        i = iq_data[0::2].astype(np.float32) / 2048.0
        q = iq_data[1::2].astype(np.float32) / 2048.0
        samples = i + 1j * q
        
        # Calculate statistics
        mean_power = np.mean(np.abs(samples)**2)
        peak_power = np.max(np.abs(samples)**2)
        
        print(f"  Mean power: {10*np.log10(mean_power + 1e-12):.1f} dBm")
        print(f"  Peak power: {10*np.log10(peak_power + 1e-12):.1f} dBm")
        
        if mean_power < 1e-6:
            print("  ⚠ Very low signal level - check antenna connection")
        
    except Exception as e:
        rx.enable = False  # Make sure RX is disabled
        print(f"✗ Failed to receive samples: {e}")
        print("\nPossible causes:")
        print("  1. USB bandwidth issue - try USB 3.0 port")
        print("  2. Buffer configuration - try smaller buffer_size")
        print("  3. Sample rate too high - try 1 MS/s")
        return False
    
    # Step 6: Test TX channel (optional)
    print("\n[Step 6] Testing TX channel configuration...")
    try:
        tx = sdr.Channel(_bladerf.CHANNEL_TX(0))
        tx.frequency = 100e6
        tx.sample_rate = 2e6
        tx.bandwidth = 1.5e6
        tx.gain = 20
        print("✓ TX channel configured")
        
    except Exception as e:
        print(f"⚠ TX configuration failed (non-critical): {e}")
    
    print("\n" + "=" * 60)
    print("✓ All basic tests passed!")
    print("  Your BladeRF 2.0 is working correctly")
    print("=" * 60)
    
    return True


def test_different_sample_rates():
    """
    Test different sample rates to find what works
    """
    print("\n" + "=" * 60)
    print("Testing Different Sample Rates")
    print("=" * 60)
    
    sdr = _bladerf.BladeRF()
    rx = sdr.Channel(_bladerf.CHANNEL_RX(0))
    rx.frequency = 100e6
    rx.gain = 20
    
    # Test different rates
    test_rates = [1e6, 2e6, 5e6, 10e6, 20e6]
    
    for rate in test_rates:
        print(f"\nTesting {rate/1e6:.1f} MS/s...")
        
        try:
            # Configure rate
            rx.sample_rate = rate
            rx.bandwidth = rate * 0.75
            
            # Configure buffers based on rate
            if rate > 10e6:
                buffer_size = 16384
            else:
                buffer_size = 8192
            
            sdr.sync_config(
                layout=_bladerf.ChannelLayout.RX_X1,
                fmt=_bladerf.Format.SC16_Q11,
                num_buffers=16,
                buffer_size=buffer_size,
                num_transfers=8,
                stream_timeout=3500
            )
            
            # Try to receive
            n_samples = 10240  # Small test
            rx_buffer = bytearray(n_samples * 4)
            
            rx.enable = True
            time.sleep(0.01)
            
            start = time.time()
            sdr.sync_rx(rx_buffer, n_samples, timeout_ms=1000)
            elapsed = time.time() - start
            
            rx.enable = False
            
            effective_rate = n_samples / elapsed / 1e6
            print(f"  ✓ Success! Effective rate: {effective_rate:.2f} MS/s")
            
        except Exception as e:
            rx.enable = False
            print(f"  ✗ Failed: {e}")
    
    print("\n" + "=" * 60)
    print("Sample rate test complete")
    print("=" * 60)


if __name__ == "__main__":
    import sys
    
    # Run basic test
    if simple_bladerf_test():
        
        # If basic test passes, optionally test different rates
        if len(sys.argv) > 1 and sys.argv[1] == "--test-rates":
            test_different_sample_rates()
        else:
            print("\nTip: Run with --test-rates to test different sample rates")
    else:
        print("\n✗ Basic test failed. Please fix the issues above.")
        sys.exit(1)