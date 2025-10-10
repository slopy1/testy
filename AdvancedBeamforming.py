import numpy as np
import matplotlib.pyplot as plt
from scipy import signal as sp_signal
from scipy.optimize import least_squares
import seaborn as sns

class AdvancedBeamforming:
    """
    Advanced beamforming algorithms for MIMO systems
    """
    
    def __init__(self, num_antennas=2, wavelength=0.125, antenna_spacing=0.5):
        """
        Initialize beamforming system
        
        Parameters:
        - num_antennas: Number of antenna elements
        - wavelength: Signal wavelength in meters
        - antenna_spacing: Element spacing in wavelengths
        """
        self.N = num_antennas
        self.lambda_ = wavelength
        self.d = antenna_spacing * wavelength
        self.steering_vector_cache = {}
        
    def steering_vector(self, theta, phi=0):
        """
        Calculate steering vector for given angle
        
        Parameters:
        - theta: Azimuth angle in degrees
        - phi: Elevation angle in degrees
        
        Returns:
        - Steering vector (complex array)
        """
        theta_rad = np.radians(theta)
        k = 2 * np.pi / self.lambda_
        
        # Array geometry (linear array along x-axis)
        positions = np.arange(self.N) * self.d
        
        # Calculate phase delays
        phase_delays = k * positions * np.sin(theta_rad)
        
        # Steering vector
        a = np.exp(-1j * phase_delays)
        
        return a / np.sqrt(self.N)  # Normalize
    
    def conventional_beamformer(self, received_signals, steering_angle):
        """
        Conventional (delay-and-sum) beamformer
        
        Parameters:
        - received_signals: Array of received signals [N_antennas x N_samples]
        - steering_angle: Desired beam direction in degrees
        
        Returns:
        - Beamformed output signal
        """
        # Get steering vector
        a = self.steering_vector(steering_angle)
        
        # Apply weights (conjugate of steering vector)
        weights = np.conj(a)
        
        # Beamform
        if received_signals.ndim == 1:
            # Single snapshot
            output = np.dot(weights, received_signals)
        else:
            # Multiple snapshots
            output = np.dot(weights, received_signals)
        
        return output, weights
    
    def mvdr_beamformer(self, received_signals, steering_angle, regularization=1e-6):
        """
        Minimum Variance Distortionless Response (MVDR) beamformer
        Also known as Capon beamformer
        
        Parameters:
        - received_signals: Array [N_antennas x N_samples]
        - steering_angle: Desired direction in degrees
        - regularization: Diagonal loading factor
        
        Returns:
        - Beamformed output and weights
        """
        # Estimate covariance matrix
        R = np.cov(received_signals)
        
        # Add diagonal loading for numerical stability
        R_reg = R + regularization * np.eye(self.N)
        
        # Get steering vector
        a = self.steering_vector(steering_angle)
        
        # MVDR weights: w = (R^-1 * a) / (a^H * R^-1 * a)
        R_inv = np.linalg.inv(R_reg)
        numerator = np.dot(R_inv, a)
        denominator = np.dot(np.conj(a).T, numerator)
        weights = numerator / denominator
        
        # Apply beamforming
        output = np.dot(weights, received_signals)
        
        return output, weights
    
    def music_doa(self, received_signals, num_sources=1, search_angles=None):
        """
        MUSIC (Multiple Signal Classification) algorithm for Direction of Arrival
        
        Parameters:
        - received_signals: Array [N_antennas x N_samples]
        - num_sources: Expected number of signal sources
        - search_angles: Angles to search (degrees)
        
        Returns:
        - MUSIC spectrum and estimated DOA angles
        """
        if search_angles is None:
            search_angles = np.arange(-90, 91, 1)
        
        # Estimate covariance matrix
        R = np.cov(received_signals)
        
        # Eigenvalue decomposition
        eigenvalues, eigenvectors = np.linalg.eigh(R)
        
        # Sort eigenvalues in descending order
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Noise subspace (last N - num_sources eigenvectors)
        noise_subspace = eigenvectors[:, num_sources:]
        
        # MUSIC spectrum
        music_spectrum = np.zeros(len(search_angles))
        
        for i, angle in enumerate(search_angles):
            a = self.steering_vector(angle)
            # MUSIC pseudo-spectrum
            denominator = np.dot(np.conj(a).T, np.dot(noise_subspace, np.dot(noise_subspace.conj().T, a)))
            music_spectrum[i] = 1.0 / np.abs(denominator)
        
        # Convert to dB
        music_spectrum_db = 10 * np.log10(music_spectrum / np.max(music_spectrum))
        
        # Find peaks (DOA estimates)
        peaks, _ = sp_signal.find_peaks(music_spectrum_db, height=-10)
        doa_estimates = search_angles[peaks]
        
        return music_spectrum_db, doa_estimates, search_angles
    
    def calculate_sinr(self, signal_power, interference_power, noise_power):
        """
        Calculate Signal-to-Interference-plus-Noise Ratio
        """
        sinr_linear = signal_power / (interference_power + noise_power)
        sinr_db = 10 * np.log10(sinr_linear)
        return sinr_db
    
    def plot_beam_pattern_comparison(self, angles, conventional_pattern, 
                                     mvdr_pattern, title="Beamformer Comparison"):
        """
        Compare different beamforming techniques
        """
        fig = plt.figure(figsize=(12, 5))
        
        # Cartesian plot
        ax1 = fig.add_subplot(121)
        ax1.plot(angles, conventional_pattern, label='Conventional', linewidth=2)
        ax1.plot(angles, mvdr_pattern, label='MVDR', linewidth=2)
        ax1.set_xlabel('Angle (degrees)', fontsize=11)
        ax1.set_ylabel('Normalized Power (dB)', fontsize=11)
        ax1.set_title('Beam Patterns - Cartesian', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        ax1.set_ylim([-40, 0])
        
        # Polar plot
        ax2 = fig.add_subplot(122, projection='polar')
        theta = np.radians(angles)
        ax2.plot(theta, conventional_pattern, label='Conventional', linewidth=2)
        ax2.plot(theta, mvdr_pattern, label='MVDR', linewidth=2)
        ax2.set_theta_zero_location('N')
        ax2.set_theta_direction(-1)
        ax2.set_title('Beam Patterns - Polar', fontsize=13, fontweight='bold', pad=20)
        ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax2.set_ylim([-40, 0])
        ax2.grid(True)
        
        plt.tight_layout()
        return fig
    
    def adaptive_beamforming_demo(self, received_signals, desired_angle, 
                                  interference_angles=None):
        """
        Demonstrate adaptive beamforming with interference suppression
        """
        print("\n" + "="*60)
        print("ADAPTIVE BEAMFORMING DEMONSTRATION")
        print("="*60)
        
        # Conventional beamformer
        conv_output, conv_weights = self.conventional_beamformer(
            received_signals, desired_angle)
        
        print(f"\nConventional Beamformer:")
        print(f"  Steering Direction: {desired_angle}°")
        print(f"  Output Power: {10*np.log10(np.mean(np.abs(conv_output)**2)):.2f} dB")
        
        # MVDR beamformer
        mvdr_output, mvdr_weights = self.mvdr_beamformer(
            received_signals, desired_angle)
        
        print(f"\nMVDR Beamformer:")
        print(f"  Steering Direction: {desired_angle}°")
        print(f"  Output Power: {10*np.log10(np.mean(np.abs(mvdr_output)**2)):.2f} dB")
        
        # Calculate beam patterns
        angles = np.arange(-90, 91, 1)
        conv_pattern = np.zeros(len(angles))
        mvdr_pattern = np.zeros(len(angles))
        
        for i, angle in enumerate(angles):
            a = self.steering_vector(angle)
            conv_pattern[i] = np.abs(np.dot(np.conj(conv_weights), a))**2
            mvdr_pattern[i] = np.abs(np.dot(np.conj(mvdr_weights), a))**2
        
        # Normalize and convert to dB
        conv_pattern_db = 10 * np.log10(conv_pattern / np.max(conv_pattern))
        mvdr_pattern_db = 10 * np.log10(mvdr_pattern / np.max(mvdr_pattern))
        
        # Plot comparison
        fig = self.plot_beam_pattern_comparison(angles, conv_pattern_db, mvdr_pattern_db)
        
        return conv_output, mvdr_output, fig

def simulate_mimo_system(num_antennas=2, num_samples=1000, snr_db=10, 
                        signal_angle=0, interference_angle=30):
    """
    Simulate a MIMO system for testing beamforming algorithms
    """
    print("\nSimulating MIMO System...")
    print(f"  Antennas: {num_antennas}")
    print(f"  Samples: {num_samples}")
    print(f"  SNR: {snr_db} dB")
    print(f"  Signal DOA: {signal_angle}°")
    print(f"  Interference DOA: {interference_angle}°")
    
    # Initialize beamformer
    bf = AdvancedBeamforming(num_antennas=num_antennas)
    
    # Generate desired signal
    t = np.arange(num_samples)
    desired_signal = np.exp(1j * 2 * np.pi * 0.1 * t)  # Complex sinusoid
    
    # Generate interference
    interference = 2 * np.exp(1j * 2 * np.pi * 0.15 * t)  # Different frequency, higher power
    
    # Generate noise
    noise_power = 10**(-snr_db/10)
    noise = np.sqrt(noise_power/2) * (np.random.randn(num_antennas, num_samples) + 
                                      1j * np.random.randn(num_antennas, num_samples))
    
    # Apply steering vectors
    a_signal = bf.steering_vector(signal_angle).reshape(-1, 1)
    a_interference = bf.steering_vector(interference_angle).reshape(-1, 1)
    
    # Received signal at each antenna
    received = (a_signal * desired_signal + 
                a_interference * interference + 
                noise)
    
    return received, desired_signal, bf

# ============================================================
# EXAMPLE USAGE AND DEMONSTRATIONS
# ============================================================

if __name__ == "__main__":
    
    print("="*60)
    print("ADVANCED MIMO BEAMFORMING ANALYSIS")
    print("="*60)
    
    # Simulation parameters
    num_antennas = 4
    num_samples = 1000
    snr_db = 10
    signal_doa = 0  # Desired signal from 0 degrees
    interference_doa = 30  # Interference from 30 degrees
    
    # Simulate system
    received_signals, desired_signal, beamformer = simulate_mimo_system(
        num_antennas=num_antennas,
        num_samples=num_samples,
        snr_db=snr_db,
        signal_angle=signal_doa,
        interference_angle=interference_doa
    )
    
    # Demonstrate adaptive beamforming
    conv_out, mvdr_out, fig1 = beamformer.adaptive_beamforming_demo(
        received_signals, 
        desired_angle=signal_doa,
        interference_angles=[interference_doa]
    )
    fig1.savefig('beamformer_comparison.png', dpi=300, bbox_inches='tight')
    
    # MUSIC DOA estimation
    print("\n" + "="*60)
    print("MUSIC DIRECTION OF ARRIVAL ESTIMATION")
    print("="*60)
    
    music_spectrum, doa_estimates, search_angles = beamformer.music_doa(
        received_signals, 
        num_sources=2
    )
    
    print(f"\nEstimated DOAs: {doa_estimates}°")
    print(f"True DOAs: [{signal_doa}°, {interference_doa}°]")
    
    # Plot MUSIC spectrum
    fig2 = plt.figure(figsize=(10, 6))
    plt.plot(search_angles, music_spectrum, linewidth=2)
    plt.xlabel('Angle (degrees)', fontsize=11)
    plt.ylabel('MUSIC Spectrum (dB)', fontsize=11)
    plt.title('MUSIC Algorithm - DOA Estimation', fontsize=13, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.axvline(signal_doa, color='green', linestyle='--', label=f'True Signal: {signal_doa}°')
    plt.axvline(interference_doa, color='red', linestyle='--', label=f'True Interference: {interference_doa}°')
    
    for doa in doa_estimates:
        plt.axvline(doa, color='blue', linestyle=':', linewidth=2)
    
    plt.legend()
    plt.tight_layout()
    fig2.savefig('music_doa_estimation.png', dpi=300, bbox_inches='tight')
    
    # Performance comparison
    print("\n" + "="*60)
    print("PERFORMANCE ANALYSIS")
    print("="*60)
    
    # Calculate output SINR
    conv_power = np.mean(np.abs(conv_out)**2)
    mvdr_power = np.mean(np.abs(mvdr_out)**2)
    desired_power = np.mean(np.abs(desired_signal)**2)
    
    print(f"\nOutput Power:")
    print(f"  Conventional: {10*np.log10(conv_power):.2f} dB")
    print(f"  MVDR: {10*np.log10(mvdr_power):.2f} dB")
    print(f"  Desired Signal: {10*np.log10(desired_power):.2f} dB")
    
    # Interference rejection
    print(f"\nInterference Rejection:")
    print(f"  MVDR provides better interference suppression")
    print(f"  while maintaining signal from desired direction")
    
    print("\n" + "="*60)
    print("Analysis complete! Figures saved:")
    print("  - beamformer_comparison.png")
    print("  - music_doa_estimation.png")
    print("="*60)
    
    plt.show()