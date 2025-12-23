
import numpy as np
from astropy.io import fits
from astropy import units as u
from astropy.wcs import WCS
from photutils.aperture import  SkyCircularAperture, aperture_photometry
from astropy.coordinates import SkyCoord, Angle
from scipy.ndimage import center_of_mass

def center_of_mass_plane (data, wcs, mask=None, coords=True, center=None, rect=(10,10)):
        aux = np.copy(data)
        if mask is not None:
            aux[~(mask)] = 0.
        else:
            if center is not None:
                aux = aux * 0.
                x0 = int(center[0] - rect[0]/2)
                x1 = int(center[0] + rect[0]/2)
                y0 = int(center[1] - rect[1]/2)
                y1 = int(center[1] + rect[1]/2)
                aux[y0:y1, x0:x1] = np.copy(data[y0:y1, x0:x1])
                #aux[x0:x1, y0:y1] = np.copy(data[x0:x1, y0:y1])

        aux[np.isnan(aux)] = 0.
        cm = center_of_mass(aux)
        if not coords:
            return(cm)
        else:
            position = wcs.pixel_to_world(cm[1],cm[0])
            coord_cm = SkyCoord(position, frame='icrs', unit=(u.deg, u.deg))
            coord_cm = None if np.isnan(coord_cm.ra.deg) or np.isnan(coord_cm.dec.deg) else coord_cm
            return (coord_cm)

class EspectroExtractor:
    def __init__(self, archivos):
        self.archivos = archivos
    # num 0-5
    #0 es una apertura inicial de 0.13364089
    #1 es una apertura inicial de 0.26728177
    #2 es una apertura inicial de 0.4009227
    #3 es una apertura inicial de 0.53456354
    #4 es una apertura inicial de 0.6682045
    #5 es una apertura inicial de 0.8018454
    
    def ReadingApCorr(self, filecorr):
        import asdf
        with asdf.open(filecorr) as af:
            apcorr = af.tree['apcorr_table']['apcorr']
            errapcorr = af.tree['apcorr_table']['apcorr_err']
            apradius = af.tree['apcorr_table']['radius']
            apwv = af.tree['apcorr_table']['wavelength']
        
        return apcorr, errapcorr, apradius, apwv

    def extraer(self, RA, DEC, radius = None, filecorr = None, num=None):
        Flujos = []
        Longitudes = []

        if filecorr:
            (apcorr, errapcorr, apradius, apwv) =  self.ReadingApCorr(filecorr)
            for archivo in self.archivos:
                with fits.open(archivo) as hdu:
                    header = hdu[1].header
                    data = hdu[1].data
                wcs = WCS(header).dropaxis(2)
                position = SkyCoord(RA, DEC, unit='deg', frame='icrs')
                N_imagen = data.shape[0]
                Wl = header['CRVAL3'] + np.arange(N_imagen) * header['CDELT3']
                radio_corr = np.interp(Wl, apwv, apradius[num])
                corr_flux = np.interp(Wl, apwv, apcorr[num]) 
                pixscale = np.abs(header['CDELT1']) * (np.pi / 180)
                area_pix_sr = pixscale**2
                
                flujos = np.zeros(N_imagen)
                for i in range(N_imagen):
                    aperture = SkyCircularAperture(position, r=radio_corr[i] * u.arcsec)
                    pix_aperture = aperture.to_pixel(wcs)
                    imagen = data[i, :, :]
                    phot_table = aperture_photometry(imagen, pix_aperture)
                    flujos[i] = area_pix_sr*corr_flux[i] * phot_table['aperture_sum'][0]*1e9
                Longitudes.append(Wl)
                Flujos.append(flujos)
                
        else:
            for archivo in self.archivos:
                with fits.open(archivo) as hdu:
                    header = hdu[1].header
                    data = hdu[1].data
                wcs = WCS(header).dropaxis(2)
                position = SkyCoord(RA, DEC, unit='deg', frame='icrs')
                N_imagen = data.shape[0]
                Wl = header['CRVAL3'] + np.arange(N_imagen) * header['CDELT3']
                pixscale = np.abs(header['CDELT1']) * (np.pi / 180) 
                area_pix_sr = pixscale**2
                
                flujos = np.zeros(N_imagen)
                for i in range(N_imagen):
                    omega = np.pi*(radius*(np.pi/648000))**2
                    aperture = SkyCircularAperture(position, r=radius * u.arcsec)
                    pix_aperture = aperture.to_pixel(wcs)
                    imagen = data[i, :, :]
                    phot_table = aperture_photometry(imagen, pix_aperture)
                    flujos[i] = area_pix_sr*phot_table['aperture_sum'][0]*1e9
                Longitudes.append(Wl)
                Flujos.append(flujos)
                
        return Longitudes, Flujos

    @staticmethod
    def unir_grafica(longitudes1, longitudes2, flujos1, flujos2):
        longitudes1 = np.array(longitudes1)
        longitudes2 = np.array(longitudes2)
        flujos1 = np.array(flujos1)
        flujos2 = np.array(flujos2)

        p_pequena = np.abs(longitudes2 - longitudes1[-1]).argmin()
        p_grande = np.abs(longitudes1 - longitudes2[0]).argmin()

        long1_c = longitudes1[p_grande:]
        long2_c = longitudes2[:p_pequena]
        flujo1_c = flujos1[p_grande:]
        flujo2_c = flujos2[:p_pequena]

        flujo_interp = np.interp(long2_c, long1_c, flujo1_c)
        diferencia = np.mean(flujo_interp - flujo2_c)

        longitudes = np.concatenate([longitudes1, longitudes2[p_pequena:]])
        flujos = np.concatenate([flujos1, flujos2[p_pequena:] + diferencia])

        conjunto = list(zip(longitudes, flujos))
        conjunto_ordenado = sorted(set(conjunto), key=lambda x: x[0])
        longitudes_ordenadas = np.array([x[0] for x in conjunto_ordenado])
        flujos_ordenados = np.array([x[1] for x in conjunto_ordenado])

        return longitudes_ordenadas, flujos_ordenados

    def procesar(self, lista_longitudes, lista_flujos):
        resultado_long = [lista_longitudes[0]]
        resultado_flux = [lista_flujos[0]]

        for i in range(1, len(lista_longitudes)):
            long_merged, flujo_merged = self.unir_grafica(resultado_long[-1], lista_longitudes[i], resultado_flux[-1], lista_flujos[i])
            resultado_long.append(long_merged)
            resultado_flux.append(flujo_merged)

        return resultado_long[-1], resultado_flux[-1]
    
    def procesar_total(self, RA, DEC, apradius = None, filecorr = None, num=None):
        longitudes, flujos = self.extraer(RA, DEC, apradius, filecorr, num)
        long_final, flujo_final = self.procesar(longitudes, flujos)
        Longitudes_espectro = long_final[:np.abs(long_final - 27.7).argmin()]
        Flujo_espectro = flujo_final[:np.abs(long_final - 27.7).argmin()]
        
        return Longitudes_espectro, Flujo_espectro

