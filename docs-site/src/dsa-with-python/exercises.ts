import catalog from './exercises.json'
import type { DsaExercise } from '../lib/dsaWithPython'

export const dsaExercises = catalog as DsaExercise[]

export function getExercise(id: string) {
  return dsaExercises.find((item) => item.id === id) ?? null
}

export function exercisesForDay(day: number) {
  return dsaExercises.filter((item) => item.day === day)
}
