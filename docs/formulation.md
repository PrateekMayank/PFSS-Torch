# Mathematical formulation of the staggered PFSS extrapolation

See [Source surface shape](shapes.md) for the non-spherical solver, its conventions and worked examples.

This derivation uses the equal-area grid for comparison with pfsspy. The [native ADAPT guide](adapt.md#area-and-gradients) describes the corresponding area-weighted operator for linear latitude.

The target is the **field solver** in pfsspy 1.2.0. The reference files are [grid.py](https://github.com/dstansby/pfsspy/blob/1.2.0/pfsspy/grid.py), [pfss.py](https://github.com/dstansby/pfsspy/blob/1.2.0/pfsspy/pfss.py) and [output.py](https://github.com/dstansby/pfsspy/blob/1.2.0/pfsspy/output.py). The local experiments compare against the installed release and against sunkit-magex 1.1.0. They share the same numerical heritage. The continuous harmonic fields in §9 provide the independent reference.

## 1. Physics and coordinates

Let $r$ be radius in solar radii and $R=R_{\rm ss}/R_\odot>1$. With no electric current and no magnetic monopoles in the shell, $\mathbf B=-\nabla U$ and $\nabla^2U=0$. At $r=1$, prescribe radial field $M$. At $R$, set $U$ constant, equivalent to vanishing transverse field. We remove the spherical mean of $M$ to exclude the net magnetic flux mode. A pixel change therefore includes a compensating uniform background. The potential $U$ above is distinct from the discrete stream function $\psi$ used below.

Use $\rho=\ln r$, $s=\cos\theta=\sin(\mathrm{latitude})$ and $p=\phi$ increasing eastward in the input array's longitude convention. The physical field components are $B_r,B_\theta,B_\phi$ with $\theta$ increasing southward, so $B_\theta=-B_s$. The metric is

$$
d\ell^2=r^2\left[d\rho^2+\frac{ds^2}{1-s^2}+(1-s^2)dp^2\right].
$$

For $N$ radial cells, $J$ latitude cells and even $I$ longitude cells, let $h=\ln R/N$, $d=2/J$, $q=2\pi/I$, $\Omega=dq$. Edges are $r_k=e^{kh}$, $s_j=-1+jd$, $p_i=iq$. Centers use half indices in $(\rho,s,p)$. Let $c_j=(s_j+s_{j+1})/2$. Each input cell has the same solid angle $\Omega$. Longitude is periodic with an edge at zero relative to the input map. A physical Carrington longitude needs the input map's edge offset.

| Output | Index locations in order $r,s,p$ | Shape for one map |
|---|---|---|
| Photosphere or source map | fixed radius, center, center | $J\times I$ |
| $B_r$ face | edge, center, center | $(N+1)\times J\times I$ |
| $B_\theta$ face | center, edge, center | $N\times(J+1)\times I$ |
| $B_\phi$ face | center, center, edge | $N\times J\times(I+1)$ |
| Grid vector | edge, edge, edge | $(N+1)\times(J+1)\times(I+1)\times3$ |

The last longitude edge duplicates the first. The tensor package reverses the three spatial axes of the upstream output. Its vector order is $(r,\theta,\phi)$, equivalent to reversing the component axis of the upstream grid array. Face components already have this sign/order in the upstream tuple. Array order in the equations below is $k,j,i$.

## 2. Angular discretization

Define the physical angular widths on unit radius and their dual widths

$$
D_j=\arcsin s_{j+1}-\arcsin s_j,\quad
H_j=\arcsin c_j-\arcsin c_{j-1},\quad
P_j=q\sqrt{1-c_j^2},\quad C_j=q\sqrt{1-s_j^2}.
$$

Define $F^s_j=D_j/P_j$, $F^p_j=C_j/H_j$ at interior edges, $F^p_0=F^p_J=0$, $V=F^p/\Omega$, $W=F^s/\Omega$. Fourier transform the mean-free map along longitude with $e^{-2\pi\mathrm{i}mi/I}$ and no forward normalization. The periodic second difference supplies $\mu_m=4\sin^2(\pi m/I)$. For each nonnegative mode $0\le m\le I/2$, the symmetric tridiagonal operator has entries

$$
A^m_{jj}=V_j+V_{j+1}+\mu_m W_j,\quad
A^m_{j,j-1}=-V_j,\quad A^m_{j,j+1}=-V_{j+1}.
$$

Diagonalize $A^m Q^m=Q^m\Lambda^m$ in float64. Columns of $Q^m$ are orthonormal. Let $z_{\ell m}=(Q^m)^T_{\ell,:}\widehat M_{:,m}$. The index $\ell$ labels a discrete eigenvector within a fixed $m$, and need not equal the degree of a continuous harmonic. Drop the constant eigenvector $(\ell,m)=(0,0)$ by zeroing its column and supplying a harmless positive placeholder eigenvalue. All other modes participate. Explicit mean subtraction before projection also suppresses roundoff from a large offset. The angular geometry depends only on $I,J$ and can be cached across maps and $R$.

## 3. Radial recurrence and stable evaluation

For eigenvalue $\lambda>0$, write $E=e^h$, $\delta=\lambda\sinh(h)(E-1)$. Zero discrete current gives

$$
u_{k+1}-(1+E+\delta)u_k+Eu_{k-1}=0,\qquad
u_0=z/\lambda,\qquad u_N=u_{N-1}.
$$

The last condition is on the final staggered interval. Roots are $f_\pm=F\pm\sqrt{F^2-E}$ with $2F=1+E+\delta$ and $f_-=E/f_+$. The upstream solution combines $c f_+^k+d' f_-^k$ where $c+d'=z/\lambda$ and

$$
\frac{c}{d'}=\frac{1-f_-}{f_+-1}\left(\frac{f_-}{f_+}\right)^{N-1}.
$$

Directly raising $f_+$ to large powers can overflow even when the final result is small. Set $t=E-1+\delta$, $f_+-1=(t+\sqrt{t^2+4\delta})/2$, $b=\ln f_+$, $a=b-h$, $L=N-1$, $\eta=(1-e^{-a})/(e^b-1)$. Using $k'=\min(k,L)$ gives the same transfer in terms of decaying exponentials

$$
T_k=\frac{e^{-ak'}+\eta e^{-aL-b(L-k')}}{1+\eta e^{-(a+b)L}},
\qquad u_k=(z/\lambda)T_k.
$$

The implementation uses expm1 and log1p to preserve precision for small $h$. Tying the final two samples makes their difference exactly zero. Reconstruct the real stream function at each radial edge by multiplying by $Q^m$ and applying the real inverse FFT with normalization $1/I$.

**Direct radial path.** The angular curl on a radial face applies $A^m$ to the stream function and divides by $r_k^2$. In eigen-coordinates $\lambda$ cancels. At $R$ synthesize $zT_N/R^2$ directly. This computes all face-centered source pixels without storing the interior volume. Agreement with the complete curl is tested separately.

## 4. Edge potentials and discrete curl

Set the radial edge potential to zero. The other two edge integrals at radius $k$ are

$$
L^s_{j,i}=F^s_j(\psi_{j,i-1}-\psi_{j,i}),\qquad
L^p_{j,i}=F^p_j(\psi_{j,i}-\psi_{j-1,i}).
$$

Use zero $L^p$ at both poles. With forward differences $\Delta$ along the indicated index, Stokes' theorem gives integrated fluxes

$$
G^r=\Delta_i L^s-\Delta_j L^p,\quad
G^s=\Delta_k L^p,\quad G^p=-\Delta_k L^s.
$$

Let $A_k=(r_{k+1}^2-r_k^2)/2$. The face areas are $S^r=r_k^2\Omega$, $S^s=A_k C_j$, $S^p=A_kD_j$. Divide each flux by its area and negate the $s$ component to return $B_\theta$. The two polar $s$ faces have zero physical area. Their reported field is a boundary continuation, and contributes zero flux. Sums of signed face fluxes telescope cell by cell.

## 5. Boundary continuation and grid averaging

Use periodic longitude and the following rules on **integrated fluxes**. For $k=N$ extrapolate both tangential ghost fluxes as $G_N=2G_{N-1}-G_{N-2}$. At the inner ghost interval $k=-1$ impose zero transverse current. With $B_0^r=G_0^r/\Omega$ and $A_{-1}=(1-e^{-2h})/2$, the upstream metric ratios simplify to

$$
G^s_{-1,j,i}=e^{-h}G^s_{0,j,i}
+A_{-1}(e^h-1)F^p_j(B^r_{0,j-1,i}-B^r_{0,j,i}),
$$
$$
G^p_{-1,j,i}=e^{-h}G^p_{0,j,i}
+A_{-1}(e^h-1)F^s_j(B^r_{0,j,i-1}-B^r_{0,j,i}).
$$

Across either pole use the nearest row at longitude shifted by $I/2$, with positive sign for $G^r$ and negative sign for $G^p$. The value of $G^s$ on the pole is half the nearest interior row minus half its half-turn shift. Copy the nearest area for each ghost or polar continuation. These transforms commute with the corresponding symmetric averaging operations in the implementation.

For each component at a grid point, sum the four neighboring integrated fluxes and divide by the sum of their areas, with the sign conversion for $B_\theta$. Average in $(s,p)$ for $B_r$, $(p,\rho)$ for $B_\theta$, and $(s,\rho)$ for $B_\phi$. The two adjacent radial interval areas sum to $r_k^2\sinh(2h)$ before multiplication by the angular width.

**Outer boundary caveat.** $G^s_{N-1}=G^p_{N-1}=0$ exactly, but the ghost extrapolation can give nonzero transverse components in the final averaged grid vector. Preserve these for compatibility. Use the direct source map and zero transverse components for an ideal radial source vector. Its direction is undefined where $B_r=0$.

## 6. Derivatives and sampling

For a fixed radial grid resolution $\mathbf B=P_R M$, so $J_M v=P_R v$. Reverse differentiation uses the transpose in the Euclidean tensor inner product. Apply any desired volume, area or pixel weights in the objective explicitly. No dense Jacobian is needed. For a valid vector $\mathbf u=\mathbf B/|\mathbf B|$,

$$
\delta\mathbf u=(I-\mathbf u\mathbf u^T)\delta\mathbf B/|\mathbf B|.
$$

A user threshold masks invalid vectors and zeros their output and local gradient. The mask does not have a smooth derivative at its threshold. Full unsigned open flux in input field units times $R_\odot^2$ is $\Phi=\Omega R^2\sum |B_r(R)|$. For $B_r$ in gauss multiply by the chosen solar radius in centimeters squared to get Mx. There is no factor of one half. In the radius derivative include both the changing field and $2\Phi/R$. At exactly zero the absolute value uses PyTorch's zero subgradient.

A fixed-index derivative follows $r_k=R^{k/N}$, with $dr_k/dR=kr_k/(NR)$. For a fixed physical radius $r$, let $u=N\ln(r)/\ln R$, $k=\lfloor u\rfloor$, $w=u-k$. Interpolate $(1-w)B_k+wB_{k+1}$, choosing the last valid interval at the top. Differentiation includes $(B_{k+1}-B_k)dw/dR$, where $dw/dR=-u/(R\ln R)$ inside a cell. At cell crossings these derivatives can jump. For point samples the solver transforms each neighboring spherical basis to Cartesian, interpolates trilinearly in $(\rho,s,p)$, then projects onto the requested local basis. The reference grid path uses the original components, while this sampling interface omits the upstream tracing-only dummy layer and float32 conversion.

## 7. Computational cost

With $K$ requested radial levels including required neighbors, the dense angular eigensystems cost $O(IJ^3)$ once and hold $O(IJ^2)$ numbers. Per map, synthesis costs $O(KIJ^2+KJI\log I)$, with real and imaginary parts packed for batched real matrix products. The full vector output alone takes $3(N+1)(J+1)(I+1)$ numbers. Chunking processes radial blocks with halo layers and writes directly into the inference output. Reverse mode retains graph intermediates, so its memory is higher. Caching is bounded to three angular configurations. The direct source path uses $K=1$. These cost estimates exclude fitting, magnetogram adjustments and field-line tracing.

## 8. Discrete physics diagnostics

The divergence residual is the maximum unsigned cell flux imbalance $|\Delta_kG^r+\Delta_jG^s+\Delta_iG^p|$ divided by the maximum absolute face flux. Net flux is the largest absolute signed flux sum divided by unsigned flux on each shell. For current, multiply $B_r,B_s,B_\phi$ by dual lengths $2r_k\sinh(h/2),r_{k+1/2}H_j,r_{k+1/2}P_j$ respectively. Form oriented differences around each interior dual face and normalize the maximum circulation by the largest absolute field-times-length term. The longitude difference is periodic. Degenerate polar edges and exterior dual loops are excluded. These are normalized integral residuals, not pointwise derivatives in SI units.

## 9. Independent continuous solutions

Following the single-harmonic test strategy of Stansby and Verscharen, use $Y=P_\ell(\hat n\cdot\hat r)$ for degrees 1, 2 and 3. Tilt the dipole axis by 0.6 radians about the y axis for a longitude-dependent case. The radial factors follow by combining $r^\ell$ and $r^{-\ell-1}$ in the scalar potential. With $D=\ell+(\ell+1)R^{2\ell+1}$,

$$
B_r=\frac{\ell r^{\ell-1}+(\ell+1)R^{2\ell+1}r^{-\ell-2}}{D}Y,\qquad
\mathbf B_\perp=\frac{r^{\ell-1}-R^{2\ell+1}r^{-\ell-2}}{D}\nabla_\Omega Y.
$$

Here $\nabla_\Omega=(\partial_\theta,\partial_\phi/\sin\theta)$ in the local angular basis. Exact unsigned flux is $2\pi R^2$ times the radial prefactor at $R$ times $\int_{-1}^{1}|P_\ell(x)|dx$, equal to $1,4/(3\sqrt3),13/20$ for the three integrals. Sample the input at cell centers, compare vectors on all grid nodes, and compute the median angular error on valid nodes with analytic magnitude above $10^{-8}$. The field norm is an unweighted discrete relative Euclidean norm, including the duplicated seam and polar grid points. These comparisons measure discretization and sampling error together.
