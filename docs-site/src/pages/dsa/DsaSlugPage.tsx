import { useEffect } from 'react'
import { useLocation, useParams } from 'react-router-dom'
import { readDsaProgress, writeDsaProgress } from '../../lib/dsaProgress'
import DsaDayPage from './DsaDayPage'
import {
  DsaComplexity,
  DsaJsToPython,
  DsaMistakes,
  DsaPractice,
  DsaRepositoryDecoder,
  DsaSyntaxDecoder,
  DsaTemplates,
  DsaUnknown,
} from './DsaReferencePages'

export default function DsaSlugPage() {
  const { slug = '' } = useParams()
  const location = useLocation()

  useEffect(() => {
    const state = readDsaProgress()
    state.lastPath = location.pathname
    writeDsaProgress(state)
  }, [location.pathname])

  if (/^day-[1-7]$/.test(slug)) return <DsaDayPage />
  if (slug === 'js-to-python') return <DsaJsToPython />
  if (slug === 'syntax-decoder') return <DsaSyntaxDecoder />
  if (slug === 'templates') return <DsaTemplates />
  if (slug === 'complexity') return <DsaComplexity />
  if (slug === 'mistakes') return <DsaMistakes />
  if (slug === 'repository-decoder') return <DsaRepositoryDecoder />
  if (slug === 'practice') return <DsaPractice />
  return <DsaUnknown />
}
