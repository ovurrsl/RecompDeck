# Kod İnceleme Kuralları

Bu kurallar her PR incelemesinde uygulanır. Daha önce `.cursor/rules/bugbot.md` içindeydi; araçtan bağımsız olsun diye buraya taşındı.

- **C99 ve Bellek Güvenliği (`native_runner/`):** Tüm C dosyaları `-std=c99 -Wall -Wextra -Werror` ile temiz derlenmelidir. 512 GiB `PROT_NONE` guest arena adreslerine `hle_guest_range_ok` doğrulaması olmadan doğrudan erişilmemelidir.
- **ABI İzolasyonu (`libgame.so`):** Üretilen `libgame.so` asla SDL3 veya Vulkan'a bağlanmamalıdır; yalnızca `deck-recomp-runner` sistemdeki `libSDL3.so.0`, `libvulkan.so.1` ve `libpipewire-0.3.so.0` kütüphanelerini `dlopen` ile yükler.
- **Veri Ayrımı:** Yereldeki key ve oyun dosyaları kaynak koda veya repoya gömülmez, çalışma zamanında kullanıcıdan alınır; açıklamalarda ve metadata alanlarında üçüncü parti marka/oyun adları geçmez.
- **Sürüm:** Proje erken geliştirme aşamasında olduğu için sürüm `0.0.1` olarak kalır.
